//! Family-neutral MoE settings: any family whose model routes tokens to experts may honour these.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_MOE_EXPERT_USAGE_METRICS", .scope = .common, .kind = .flag, .trim = " ", .forms = "0 or 1 (default 0; 1 counts each MoE layer's routed experts and publishes them on /metrics as tensorfold:expert_*_total)" },
};
