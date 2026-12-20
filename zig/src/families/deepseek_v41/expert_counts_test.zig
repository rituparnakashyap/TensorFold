//! Local 0114: the expert-counter step is emitted only when asked for, once per backbone MoE layer, at its layer's
//! counters; DSpark layers never count; the Prometheus text is exact.
const std = @import("std");
const t = std.testing;
const block = @import("block.zig");
const calls = @import("block_calls.zig");
const listing = @import("widths_listing.zig");
const Config = @import("config.zig").Config;
const xc = @import("expert_counts.zig");

fn widths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try listing.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try listing.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    return w;
}

fn countSteps(cs: []const calls.Call) usize {
    var n: usize = 0;
    for (cs) |c| if (c.glue and std.mem.eql(u8, c.name, "glue.expert_count")) {
        n += 1;
    };
    return n;
}

fn countRoutes(cs: []const calls.Call) usize {
    var n: usize = 0;
    for (cs) |c| if (std.mem.eql(u8, c.name, "tf_dsv41_router_gemv_v2.route")) {
        n += 1;
    };
    return n;
}

test "expert counters: off by default, the plan carries no counter step and no s.xcount role" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const c: Config = .{};
    var backbone: [40]u32 = undefined;
    for (&backbone, 0..) |*layer, i| layer.* = @intCast(i);
    for ([_]i64{ 1, 8, 32 }) |n| {
        const cs = try block.emit(a, &c, &w, .{ .limit = 8192, .rope_rows = 10240 }, &backbone, n, 4080, true);
        try t.expectEqual(@as(usize, 0), countSteps(cs));
        var plan: @import("buffers.zig").Plan = .{ .a = a };
        try plan.add(cs);
        try t.expect(!plan.sizes.contains(xc.role));
    }
}

test "expert counters: on, one step a backbone MoE layer after its router, at that layer's counters" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const c: Config = .{};
    var backbone: [40]u32 = undefined;
    for (&backbone, 0..) |*layer, i| layer.* = @intCast(i);
    const stride: i64 = xc.stride(&c);
    for ([_]i64{ 1, 8, 32 }) |n| {
        const cs = try block.emit(a, &c, &w, .{ .limit = 8192, .rope_rows = 10240, .expert_counts = true }, &backbone, n, 4080, true);
        const routes = countRoutes(cs);
        try t.expect(routes > 0);
        try t.expectEqual(routes, countSteps(cs));
        // each step follows its own layer's router and points at that layer's decode-token and decode-step counters
        var layer: i64 = 0;
        var routed = false;
        for (cs) |call| {
            if (std.mem.eql(u8, call.name, "tf_dsv41_router_gemv_v2.route")) {
                try t.expect(!routed); // a route never goes uncounted before the next one
                routed = true;
            }
            if (!(call.glue and std.mem.eql(u8, call.name, "glue.expert_count"))) continue;
            try t.expect(routed);
            routed = false;
            try t.expectEqual(@as(usize, 7), call.args.len);
            const tok = call.args[3].arg.t;
            const step = call.args[4].arg.t;
            try t.expectEqualStrings(xc.role, tok.role.buf);
            try t.expectEqualStrings(xc.role, step.role.buf);
            try t.expectEqual(calls.Dt.i64, tok.dt);
            const E = call.args[6].arg.i;
            try t.expect(E >= 1 and E <= stride);
            try t.expectEqual(@as(i64, 6), call.args[5].arg.i); // DeepSeek-V4.1: 6 routed experts a token
            // the layer is recovered from the offset: region 0 at L, region 1 at layers + L
            try t.expectEqual(@as(i64, 0), @rem(tok.offset, stride * 8));
            const L = @divExact(tok.offset, stride * 8);
            try t.expect(L >= layer and L < c.layers);
            layer = L;
            try t.expectEqual((@as(i64, c.layers) + L) * stride * 8, step.offset);
            // the pick it reads is the router's [rows, slots] pick table
            try t.expectEqualStrings("L.pick", call.args[0].arg.t.role.buf);
        }
        var plan: @import("buffers.zig").Plan = .{ .a = a };
        try plan.add(cs);
        try t.expect(plan.sizes.get(xc.role).? <= xc.bytes(&c));
    }
}

test "expert counters: DSpark draft layers never count" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try widths(a);
    const c: Config = .{};
    for ([_]u32{ 40, 41, 42 }) |layer| {
        const cs = try block.emit(a, &c, &w, .{ .expert_counts = true }, &.{layer}, 8, 4000, false);
        try t.expectEqual(@as(usize, 0), countSteps(cs));
    }
}

test "expert counters: the published usage views the three regions in place" {
    var mem: [3 * 2 * 3]u64 align(16) = @splat(0);
    mem[0 * 6 + 0 * 3 + 2] = 5; // decode tokens, layer 0, expert 2
    mem[1 * 6 + 1 * 3 + 1] = 1; // decode steps, layer 1, expert 1
    mem[2 * 6 + 0 * 3 + 0] = 9; // prefill tokens, layer 0, expert 0
    const bytes: []align(16) u8 = std.mem.sliceAsBytes(mem[0..]);
    var h: xc.Host = .{ .buf = .{ .d = undefined, .bytes = bytes }, .layers = 2, .stride = 3 };
    const u = xc.Host.read(&h).?;
    try t.expectEqual(@as(u32, 2), u.layers);
    try t.expectEqual(@as(u32, 3), u.experts);
    try t.expectEqual(@as(usize, 6), u.decode_tokens.len);
    try t.expectEqual(@as(u64, 5), u.decode_tokens[2]);
    try t.expectEqual(@as(u64, 1), u.decode_steps.?[4]);
    try t.expectEqual(@as(u64, 9), u.prefill_tokens.?[0]);
    mem[0 * 6 + 0 * 3 + 2] += 1; // live views: a later add shows without a new read
    try t.expectEqual(@as(u64, 6), u.decode_tokens[2]);
}
