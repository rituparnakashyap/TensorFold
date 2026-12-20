//! Local patch 0119 (expert counters): launches added on top of the Spark recipe. Pending: no measured usage is
//! recorded here, as with the other pending DeepSeek launches. Offline nvcc 13.0.2 -arch sm_121 reported 18
//! registers, no shared or local memory, for dsv41_expert_count (cuobjdump -res-usage); measure on 13.3 to land it.
const registry = @import("registry.zig");

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "dsv41_glue dsv41_expert_count", .image = "dsv41_glue", .symbol = "dsv41_expert_count", .threads = 256, .dynamic = 0, .cluster = 1, .opt_in = false, .min_sm = 121 }, .usage = registry.none },
};
