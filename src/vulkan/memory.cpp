#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION
#include "memory.h"
#include "device_context.h"
#include <cstdlib>
#include <limits>
#include <algorithm>

VkResult VulkanBuffer::createBuffer(size_t size, MemoryUsage usage, bool orionMapped)
{
    size_ = size;
    usage_ = usage;
    VkBufferCreateInfo bufferInfo = {};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = (size + 127) & ~127; // pad to 128 bytes for safety
    bufferInfo.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |   // allow buffer device address support
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |   // allow copy from this buffer
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;    // allow copy to this buffer

    if (usage == MemoryUsage::DEVICE_ONLY) {
        bufferInfo.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; // allow shader read/write this buffer
    }

    VmaAllocationCreateInfo allocInfo = {};

    switch (usage)
    {
        case MemoryUsage::DEVICE_ONLY:
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            break;

        case MemoryUsage::HOST_TO_DEVICE:
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                              VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;

        case MemoryUsage::DEVICE_TO_HOST:
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
            allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                              VMA_ALLOCATION_CREATE_MAPPED_BIT;
            break;
    }

    if (orionMapped) {
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        allocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        allocInfo.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    }

    VkResult result = vmaCreateBuffer(owner_->allocator, &bufferInfo, &allocInfo, &buffer_, &allocation_, &allocInfo_);
    if (result != VK_SUCCESS) return result;

    // unified memory reports every heap as device-local, so only a discrete GPU's spill into host memory clears this
    VkMemoryPropertyFlags memoryFlags = 0;
    vmaGetAllocationMemoryProperties(owner_->allocator, allocation_, &memoryFlags);
    deviceLocal_ = (memoryFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

    memory_flags_ = memoryFlags;
    orion_shared_ = orionMapped;
    if (usage != MemoryUsage::DEVICE_ONLY || orionMapped) mappedData_ = allocInfo_.pMappedData;
    if (orionMapped && !mappedData_) {
        release();
        return VK_ERROR_MEMORY_MAP_FAILED;
    }

    // The device address is fixed for the buffer's lifetime, so query it once, here.
    VkBufferDeviceAddressInfo bdaInfo{};
    bdaInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdaInfo.buffer = buffer_;
    bufferAddress_ = owner_->device_table.vkGetBufferDeviceAddress(owner_->device, &bdaInfo);

    owner_->trackBuffer(this);
    return result;
}

VkResult VulkanBuffer::importHostPointer(void* ptr, size_t count)
{
    // imports the aligned pages around [ptr, ptr + count); ptr is hostOffset_ bytes into them
    const uintptr_t align = owner_->host_pointer_alignment;
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t first = start & ~(align - 1);
    const size_t size = ((start + count + align - 1) & ~(align - 1)) - first;
    if (size > owner_->host_import_max_size) return VK_ERROR_FEATURE_NOT_PRESENT;
    void* base = reinterpret_cast<void*>(first);
    hostOffset_ = start - first;
    size_ = size;

    VkMemoryHostPointerPropertiesEXT hostProps{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VkResult result = owner_->device_table.vkGetMemoryHostPointerPropertiesEXT(
        owner_->device, 
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, 
        base, 
        &hostProps
    );
    if (result != VK_SUCCESS) return result;

    VkExternalMemoryBufferCreateInfo externalInfo{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    externalInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.pNext = &externalInfo;
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    result = owner_->device_table.vkCreateBuffer(owner_->device, &bufferInfo, nullptr, &buffer_);
    
    if (result != VK_SUCCESS) 
    {
        buffer_ = VK_NULL_HANDLE;
        return result;
    }

    VkMemoryRequirements requirements{};
    owner_->device_table.vkGetBufferMemoryRequirements(owner_->device, buffer_, &requirements);

    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(owner_->allocator, &props);
    uint32_t typeIndex = UINT32_MAX;
    for (uint32_t i = 0; i < props->memoryTypeCount; i++) {
        bool allowed = (requirements.memoryTypeBits & hostProps.memoryTypeBits & (1u << i)) != 0;
        if (allowed && (props->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { typeIndex = i; break; }
    }

    if (typeIndex == UINT32_MAX || requirements.size > size || size > props->memoryHeaps[props->memoryTypes[typeIndex].heapIndex].size) 
    {
        owner_->device_table.vkDestroyBuffer(owner_->device, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }

    VkImportMemoryHostPointerInfoEXT importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    importInfo.pHostPointer = base;

    VkMemoryAllocateInfo allocateInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocateInfo.pNext = &importInfo;
    allocateInfo.allocationSize = size;
    allocateInfo.memoryTypeIndex = typeIndex;

    VkDeviceMemory memory = VK_NULL_HANDLE;
    result = owner_->device_table.vkAllocateMemory(owner_->device, &allocateInfo, nullptr, &memory);
    if (result != VK_SUCCESS) memory = VK_NULL_HANDLE;
    else result = owner_->device_table.vkBindBufferMemory(owner_->device, buffer_, memory, 0);
    
    if (result != VK_SUCCESS) 
    {
        owner_->device_table.vkDestroyBuffer(owner_->device, buffer_, nullptr);
        if (memory != VK_NULL_HANDLE) owner_->device_table.vkFreeMemory(owner_->device, memory, nullptr);
        buffer_ = VK_NULL_HANDLE;
        return result;
    }

    allocInfo_.deviceMemory = memory;
    allocInfo_.size = size;
    imported_ = true;
    owner_->trackBuffer(this);
    return VK_SUCCESS;
}

// Own the entire aligned allocation; never import pages belonging to another tensor.
VkResult VulkanBuffer::createOrionImported(size_t size)
{
    if (!owner_->support_external_memory_host) return VK_ERROR_EXTENSION_NOT_PRESENT;
    const size_t align = std::max<size_t>(owner_->host_pointer_alignment, alignof(void*));
    if (size > SIZE_MAX - 127 || align > SIZE_MAX / 2) return VK_ERROR_OUT_OF_HOST_MEMORY;
    const size_t padded = (size + 127) & ~size_t(127);
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkPhysicalDeviceExternalBufferInfo query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
    query.usage = usage;
    query.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkExternalBufferProperties ext{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
    vkGetPhysicalDeviceExternalBufferProperties(owner_->physicalDevice, &query, &ext);
    const auto features = ext.externalMemoryProperties.externalMemoryFeatures;
    if (!(features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ||
        (features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT)) return VK_ERROR_FEATURE_NOT_PRESENT;

    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = query.handleType;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.pNext = &external;
    info.size = padded;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    auto& vk = owner_->device_table;
    VkBuffer buf = VK_NULL_HANDLE;
    VkResult result = vk.vkCreateBuffer(owner_->device, &info, nullptr, &buf);
    if (result != VK_SUCCESS) return result;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* raw = nullptr;
    auto fail = [&](VkResult error) {
        vk.vkDestroyBuffer(owner_->device, buf, nullptr);
        if (mem) vk.vkFreeMemory(owner_->device, mem, nullptr);
        std::free(raw);
        return error;
    };
    VkMemoryRequirements req{};
    vk.vkGetBufferMemoryRequirements(owner_->device, buf, &req);
    if (req.size > SIZE_MAX - 2 * align) return fail(VK_ERROR_OUT_OF_HOST_MEMORY);
    const size_t bytes = (static_cast<size_t>(req.size) + align - 1) & ~(align - 1);
    if (bytes > owner_->host_import_max_size) return fail(VK_ERROR_FEATURE_NOT_PRESENT);
    raw = std::malloc(bytes + align - 1);
    if (!raw) return fail(VK_ERROR_OUT_OF_HOST_MEMORY);
    void* base = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(raw) + align - 1) & ~(uintptr_t(align) - 1));
    VkMemoryHostPointerPropertiesEXT host{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    result = vk.vkGetMemoryHostPointerPropertiesEXT(owner_->device, query.handleType, base, &host);
    if (result != VK_SUCCESS) return fail(result);
    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(owner_->allocator, &props);
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
    vmaGetHeapBudgets(owner_->allocator, budgets);
    uint32_t best = UINT32_MAX;
    int score = -1;
    const auto needed = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < props->memoryTypeCount; ++i) {
        const auto flags = props->memoryTypes[i].propertyFlags;
        const auto heap = props->memoryTypes[i].heapIndex;
        if (!(req.memoryTypeBits & host.memoryTypeBits & (1u << i)) || (flags & needed) != needed ||
            bytes > budgets[heap].budget || budgets[heap].usage > budgets[heap].budget - bytes) continue;
        int rank = ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 2 : 0) +
                   ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? 1 : 0);
        if (rank > score) { best = i; score = rank; }
    }
    if (best == UINT32_MAX) return fail(VK_ERROR_FEATURE_NOT_PRESENT);
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = query.handleType;
    imp.pHostPointer = base;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.pNext = &imp;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.pNext = &flags;
    alloc.allocationSize = bytes;
    alloc.memoryTypeIndex = best;
    result = vk.vkAllocateMemory(owner_->device, &alloc, nullptr, &mem);
    if (result != VK_SUCCESS) { mem = VK_NULL_HANDLE; return fail(result); }
    result = vk.vkBindBufferMemory(owner_->device, buf, mem, 0);
    if (result != VK_SUCCESS) return fail(result);
    VkBufferDeviceAddressInfo addr{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addr.buffer = buf;
    const auto bda = vk.vkGetBufferDeviceAddress(owner_->device, &addr);
    if (!bda) return fail(VK_ERROR_FEATURE_NOT_PRESENT);
    buffer_ = buf;
    allocInfo_.deviceMemory = mem;
    allocInfo_.size = bytes;
    size_ = bytes;
    usage_ = MemoryUsage::DEVICE_ONLY;
    mappedData_ = base;
    owned_host_ = raw;
    bufferAddress_ = bda;
    memory_flags_ = props->memoryTypes[best].propertyFlags;
    deviceLocal_ = (memory_flags_ & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    imported_ = true;
    orion_shared_ = true;
    owner_->trackBuffer(this);
    return VK_SUCCESS;
}

void VulkanBuffer::release()
{
    if (buffer_ == VK_NULL_HANDLE) return;
    if (imported_) 
    {
        owner_->device_table.vkDestroyBuffer(owner_->device, buffer_, nullptr);
        owner_->device_table.vkFreeMemory(owner_->device, allocInfo_.deviceMemory, nullptr);
        buffer_ = VK_NULL_HANDLE;
        allocInfo_ = {};
        imported_ = false;
        std::free(owned_host_);
        owned_host_ = nullptr;
        mappedData_ = nullptr;
        return;
    }

    vmaDestroyBuffer(owner_->allocator, buffer_, allocation_);
    buffer_ = VK_NULL_HANDLE;
    allocation_ = VK_NULL_HANDLE;
    mappedData_ = nullptr;
}

VulkanBuffer::~VulkanBuffer()
{
    if (buffer_ == VK_NULL_HANDLE) return;
    owner_->untrackBuffer(this);
    release();
}

// imported host memory is host-coherent and has no VMA allocation
void VulkanBuffer::invalidate() { if (!imported()) vmaInvalidateAllocation(owner_->allocator, allocation_, 0, VK_WHOLE_SIZE); }
void VulkanBuffer::flush() { if (!imported()) vmaFlushAllocation(owner_->allocator, allocation_, 0, VK_WHOLE_SIZE); }
