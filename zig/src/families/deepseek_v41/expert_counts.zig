//! Local 0119: routed-expert usage counters (TF_MOE_EXPERT_USAGE_METRICS=1), for an expert heat map.
//!
//! Every backbone MoE layer adds its routed picks to u64 counters in the persistent role "s.xcount", laid out as
//! three regions of [layers][stride] counters:
//!   region 0  decode tokens  one per routed pick (slots < K, real experts only; shared slot and pruned slots skipped)
//!   region 1  decode steps   one per expert in a step's unique set (the experts a decode step had to read)
//!   region 2  prefill tokens one per routed pick of a prompt pass
//! The glue step runs on every rank (identical plans). Rank 0 binds the role to mapped host memory and publishes it
//! through LaneHost.expert_usage, so /metrics renders it with plain loads: no CUDA call beside a capture, no copy.
//! Off (unset or 0), nothing is emitted and the plans are byte-identical to the stock engine.

const std = @import("std");
const cuda = @import("cuda");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const Config = @import("config.zig").Config;

pub const role = "s.xcount";
pub const Phase = enum { decode, prefill };
const regions = 3;

/// The counter stride: the most routed experts any backbone layer has.
pub fn stride(cfg: *const Config) u32 {
    var m: u32 = 0;
    var L: u32 = 0;
    while (L < cfg.layers) : (L += 1) if (cfg.isBackbone(L)) {
        m = @max(m, cfg.expertsOf(L).count);
    };
    return @max(m, 1);
}

pub fn bytes(cfg: *const Config) usize {
    return @as(usize, regions) * cfg.layers * stride(cfg) * 8;
}

fn offset(cfg: *const Config, region: u32, L: u32) i64 {
    return @intCast((@as(u64, region) * cfg.layers + L) * stride(cfg) * 8);
}

/// The glue step after layer L's router (decode: after the group, so `uids`/`ucount` hold the step's unique set).
pub fn emit(e: anytype, L: u32, pick: calls.Arg, K: u32, E: u32, phase: Phase, uids: ?calls.Arg, ucount: ?calls.Arg) !void {
    if (L >= e.cfg.layers) return;
    const n: i64 = E;
    const tok = try e.view(.{ .buf = role }, .i64, &.{n}, &.{1}, offset(e.cfg, if (phase == .decode) 0 else 2, L));
    const step = if (phase == .decode and uids != null) try e.view(.{ .buf = role }, .i64, &.{n}, &.{1}, offset(e.cfg, 1, L)) else try e.empty(.i64);
    try e.glue("expert_count", &.{
        pick,
        uids orelse try e.empty(.i32),
        ucount orelse try e.empty(.i32),
        tok,
        step,
        .{ .i = K },
        .{ .i = E },
    });
}

/// Rank 0's counters: mapped host memory the kernels add to and the dump thread reads.
pub const Host = struct {
    buf: cuda.HostBuffer,
    layers: u32,
    stride: u32,

    /// Binds "s.xcount" to fresh zeroed mapped host memory before the runner allocates its plan.
    pub fn bind(gpa: std.mem.Allocator, d: *const cuda.Driver, r: *run.Runner, cfg: *const Config) !*Host {
        const h = try gpa.create(Host);
        errdefer gpa.destroy(h);
        h.* = .{ .buf = try cuda.HostBuffer.allocMapped(d, bytes(cfg)), .layers = cfg.layers, .stride = stride(cfg) };
        errdefer h.buf.free();
        @memset(h.buf.bytes, 0);
        try r.external(role, try h.buf.device());
        return h;
    }

    pub fn deinit(h: *Host, gpa: std.mem.Allocator) void {
        h.buf.free();
        gpa.destroy(h);
    }

    fn counters(h: *const Host) []const u64 {
        const p: [*]const u64 = @ptrCast(@alignCast(h.buf.bytes.ptr));
        return p[0 .. @as(usize, regions) * h.layers * h.stride];
    }

    /// LaneHost.expert_usage's read: the three regions as live views (HTTP threads; plain loads only).
    pub fn read(ctx: *anyopaque) ?@import("engine_api").ExpertUsage {
        const h: *const Host = @ptrCast(@alignCast(ctx));
        return h.usage();
    }

    pub fn usage(h: *const Host) @import("engine_api").ExpertUsage {
        const c = h.counters();
        const n = @as(usize, h.layers) * h.stride;
        return .{ .layers = h.layers, .experts = h.stride, .decode_tokens = c[0..n], .decode_steps = c[n .. 2 * n], .prefill_tokens = c[2 * n .. 3 * n] };
    }
};

test "layout: three regions of layers x stride u64 counters" {
    var cfg: Config = .{};
    const s = stride(&cfg);
    try std.testing.expect(s >= 1);
    try std.testing.expectEqual(@as(usize, 3) * cfg.layers * s * 8, bytes(&cfg));
    try std.testing.expectEqual(@as(i64, 0), offset(&cfg, 0, 0));
    try std.testing.expectEqual(@as(i64, @intCast((@as(u64, cfg.layers) + 3) * s * 8)), offset(&cfg, 1, 3));
}
