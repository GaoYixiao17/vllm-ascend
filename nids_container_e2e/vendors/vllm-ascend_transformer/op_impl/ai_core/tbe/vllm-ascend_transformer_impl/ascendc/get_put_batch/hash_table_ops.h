// SPDX-License-Identifier: Apache-2.0
// hash_table_ops.h
//
// key→remoteOffset hash 表：device 侧查表/插表原语。
//
// hash 表布局（uint64[N, 2]，N 必须是 2 的幂）：
//   slot[i][0] = key（storage_id；0 = 空槽）
//   slot[i][1] = remoteOffset（server MR 内偏移，字节；0 = 未命中哨兵）
//
// 最后一个 slot[N-1] 保留为全局递增 offset 分配器：
//   slot[N-1][0] = 下一个可分配的 remoteOffset（初始值 = blockSize）
//   slot[N-1][1] = 已分配 slot 数（调试用）
//
// hash 函数：slot = key & (N-2)（屏蔽最高位和 reserved slot）
// 冲突处理：线性探测（+1 mod N-1）
//
// 哨兵约定：0 = 未命中/表满（offset 永远 >= blockSize > 0，故 0 不与合法 offset 冲突）
//
// 查表（GET/PUT 共用）：返回 remoteOffset（>0）或 0（未命中）
// 插表（PUT 专用）：找到空槽或 key 已存在则写入，返回 remoteOffset；表满返回 0

#ifndef HASH_TABLE_OPS_H
#define HASH_TABLE_OPS_H

#include "kernel_operator.h"

namespace hash_table {

// hash 表元数据 slot 索引（最后一个 slot）
__aicore__ inline uint32_t MetaSlotIdx(uint32_t capacity) {
    return capacity - 1;
}

// hash 函数：屏蔽最高位（int63 → 非负），再 & (capacity-2) 避开 reserved slot
__aicore__ inline uint32_t HashSlot(uint64_t key, uint32_t capacity) {
    // capacity 必须是 2 的幂；capacity-2 屏蔽最后一位（reserved slot）
    const uint32_t mask = (capacity > 2) ? (capacity - 2) : 1;
    return static_cast<uint32_t>(key & mask);
}

// 查表：返回 remoteOffset（>0）或 0（未找到）
// 优化：一次读 key+offset（16B 同 cacheline），命中时省第二次 GM load
__aicore__ inline uint64_t Lookup(
    __gm__ uint64_t* table,      // [capacity, 2]
    uint32_t capacity,           // 必须是 2 的幂
    uint64_t key)
{
    if (key == 0 || capacity < 4) {
        return 0;
    }
    const uint32_t start = HashSlot(key, capacity);
    const uint32_t lastSlot = MetaSlotIdx(capacity);
    for (uint32_t probe = 0; probe < capacity - 1; ++probe) {
        const uint32_t slot = (start + probe) % capacity;
        if (slot == lastSlot) {
            continue;  // 跳过 reserved 元数据 slot
        }
        const __gm__ uint64_t* entry = table + slot * 2;
        // 一次读 key+offset（16B 同 cacheline），命中时省第二次 GM load
        const uint64_t slotKey = entry[0];
        const uint64_t slotOff = entry[1];
        if (slotKey == 0) {
            return 0;  // 空槽 → key 不存在
        }
        if (slotKey == key) {
            return slotOff;  // 命中
        }
        // 冲突：线性探测下一个 slot
    }
    return 0;  // 表满且未命中
}

// 插表：key 已存在则更新 offset，不存在则找空槽插入。
// 返回 remoteOffset（>0）或 0（表满）
__aicore__ inline uint64_t Insert(
    __gm__ uint64_t* table,      // [capacity, 2]
    uint32_t capacity,           // 必须是 2 的幂
    uint64_t key,
    uint32_t blockSize)          // 新 key 的 offset 分配粒度
{
    if (key == 0 || capacity < 4) {
        return 0;
    }
    const uint32_t start = HashSlot(key, capacity);
    const uint32_t lastSlot = MetaSlotIdx(capacity);
    const __gm__ uint64_t* meta = table + lastSlot * 2;

    // 第一遍：查 key 是否已存在
    for (uint32_t probe = 0; probe < capacity - 1; ++probe) {
        const uint32_t slot = (start + probe) % capacity;
        if (slot == lastSlot) {
            continue;
        }
        const __gm__ uint64_t* entry = table + slot * 2;
        const uint64_t slotKey = entry[0];
        if (slotKey == key) {
            return entry[1];  // 已存在，返回现有 offset
        }
        if (slotKey == 0) {
            break;  // 找到空槽，跳出查表循环
        }
    }

    // 第二遍：从 start 开始找空槽插入
    for (uint32_t probe = 0; probe < capacity - 1; ++probe) {
        const uint32_t slot = (start + probe) % capacity;
        if (slot == lastSlot) {
            continue;
        }
        __gm__ uint64_t* entry = table + slot * 2;
        const uint64_t slotKey = entry[0];
        if (slotKey == 0) {
            // 分配新 offset：从元数据 slot 读下一个可用 offset
            const uint64_t nextOffset = meta[0];
            const uint64_t newOffset = (nextOffset > 0) ? nextOffset : blockSize;
            // 写入新条目（key 在前，offset 在后）
            entry[0] = key;
            entry[1] = newOffset;
            // 更新元数据：下一个可用 offset 递增 blockSize
            table[lastSlot * 2 + 0] = newOffset + blockSize;
            table[lastSlot * 2 + 1] = meta[1] + 1;  // 已分配计数
            return newOffset;
        }
    }
    return 0;  // 表满
}

// 直接写入 key→offset 映射（不分配 offset，由调用者指定）。
// 用于多核 PUT 路径：所有 core 用线性映射 blockId*blockSize 做 RDMA，
// core 0 在 PUT 后用 Put 把 key→blockId*blockSize 写入 hash 表供 host 读回。
// key 已存在则更新 offset，不存在则找空槽写入。返回 offset（>0）或 0（表满）。
__aicore__ inline uint64_t Put(
    __gm__ uint64_t* table,      // [capacity, 2]
    uint32_t capacity,           // 必须是 2 的幂
    uint64_t key,
    uint64_t offset)
{
    if (key == 0 || capacity < 4) {
        return 0;
    }
    const uint32_t start = HashSlot(key, capacity);
    const uint32_t lastSlot = MetaSlotIdx(capacity);

    // 第一遍：查 key 是否已存在
    for (uint32_t probe = 0; probe < capacity - 1; ++probe) {
        const uint32_t slot = (start + probe) % capacity;
        if (slot == lastSlot) {
            continue;
        }
        __gm__ uint64_t* entry = table + slot * 2;
        const uint64_t slotKey = entry[0];
        if (slotKey == key) {
            entry[1] = offset;  // 更新 offset
            return offset;
        }
        if (slotKey == 0) {
            break;  // 找到空槽，跳出查表循环
        }
    }

    // 第二遍：从 start 开始找空槽写入
    for (uint32_t probe = 0; probe < capacity - 1; ++probe) {
        const uint32_t slot = (start + probe) % capacity;
        if (slot == lastSlot) {
            continue;
        }
        __gm__ uint64_t* entry = table + slot * 2;
        const uint64_t slotKey = entry[0];
        if (slotKey == 0) {
            entry[0] = key;
            entry[1] = offset;
            return offset;
        }
    }
    return 0;  // 表满
}

}  // namespace hash_table

#endif  // HASH_TABLE_OPS_H
