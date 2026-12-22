import Foundation
import LLM
import NNC
import WeightsCache
import XCTest

final class WeightsCacheTests: XCTestCase {
  /// Weights read on demand hold no memory: a model streamed that way must neither be cached nor
  /// evict one that is in memory, while the same file loaded into memory is cached at its size.
  func testOnlyWeightsInMemoryAreCached() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    let path = directory.appendingPathComponent("model.ckpt").path
    let columns = 1_024
    let byteCount = UInt64(columns * columns * MemoryLayout<Float>.size)
    let input = Tensor<Float>(
      (0..<columns).map { Float($0 % 7) - 3 }, .CPU, .NC(1, columns))
    let expected: [Float] = graph.withNoGrad {
      let model = Dense(count: columns, noBias: true, name: "dense")
      let x = graph.variable(input.toGPU(0))
      model.compile(inputs: x)
      let output = model(inputs: x)[0].as(of: Float.self).rawValue.toCPU()
      graph.openStore(path) { $0.write("model", model: model) }
      return (0..<columns).map { output[0, $0] }
    }
    TensorData.makeExternalData(for: path, graph: graph)

    func run(
      _ codec: DynamicGraph.Store.Codec, cache: WeightsCache, keepsPartlyOnDemand: Bool = false
    ) {
      graph.withNoGrad {
        let model = Dense(count: columns, noBias: true, name: "dense")
        let x = graph.variable(input.toGPU(0))
        model.compile(inputs: x)
        if !cache.detach(path, to: model.parameters) {
          graph.openStore(
            path, flags: .readOnly, externalStore: TensorData.externalStore(filePath: path)
          ) {
            $0.read("model", model: model, codec: [.jit, codec])
          }
        }
        let output = model(inputs: x)[0].as(of: Float.self).rawValue.toCPU()
        XCTAssertEqual((0..<columns).map { output[0, $0] }, expected)
        cache.attach(path, from: model.parameters, keepsPartlyOnDemand: keepsPartlyOnDemand)
      }
    }

    let cache = WeightsCache(maxTotalCacheSize: byteCount, memorySubsystem: .UMA)
    run(.externalData, cache: cache)
    XCTAssertEqual(cache[path]?.size, byteCount)
    // Taken from the cache and put back.
    run(.externalData, cache: cache)
    XCTAssertEqual(cache[path]?.size, byteCount)

    let resident = try XCTUnwrap(cache.remove(at: path))
    cache["other"] = resident
    run(.externalOnDemand, cache: cache)
    XCTAssertNil(cache[path])
    XCTAssertEqual(cache["other"]?.size, byteCount)

    // Counted at what it holds, a streamed model fits beside a full cache.
    run(.externalOnDemand, cache: cache, keepsPartlyOnDemand: true)
    XCTAssertEqual(cache[path]?.size, 0)
    XCTAssertEqual(cache["other"]?.size, byteCount)
    XCTAssertEqual(cache.totalSize, byteCount)
  }

  /// The store decodes a weight of another data type than the model's into memory even when it is
  /// asked to read it on demand. The larger share decides whether such a mix is cached.
  func testMixOfStreamedAndResidentWeightsIsJudgedByItsLargerShare() throws {
    guard DeviceKind.GPUs.count > 0 else { throw XCTSkip("Metal GPU required") }
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let graph = DynamicGraph()
    // 2 MiB and 4 MiB of Float32 weights.
    let sizes: [String: UInt64] = ["small": 2 << 20, "large": 4 << 20]
    func model() -> Model {
      let x = Input()
      let small = Dense(count: 512, noBias: true, name: "small")(x)
      return Model([x], [Dense(count: 2_048, noBias: true, name: "large")(small)])
    }
    for resident in ["small", "large"] {
      let path = directory.appendingPathComponent("\(resident).ckpt").path
      try graph.withNoGrad {
        let input = graph.variable(.GPU(0), .NC(1, 1_024), of: Float.self)
        input.full(1)
        let saved = model()
        saved.compile(inputs: input)
        _ = saved(inputs: input)[0].as(of: Float.self).toCPU()
        try graph.openStore(path) { store in
          store.write("model", model: saved)
          let key = try XCTUnwrap(store.keys.first { $0.contains(resident) })
          let weight = Tensor<Float>(try XCTUnwrap(store.read(key)))
          store.write(key, tensor: Tensor<Float16>(from: weight))
        }.get()
        TensorData.makeExternalData(for: path, graph: graph)

        let streamed = model()
        streamed.compile(inputs: input)
        graph.openStore(
          path, flags: .readOnly, externalStore: TensorData.externalStore(filePath: path)
        ) {
          $0.read("model", model: streamed, codec: [.jit, .externalOnDemand])
        }
        _ = streamed(inputs: input)[0].as(of: Float.self).toCPU()
        let cache = WeightsCache(maxTotalCacheSize: 1 << 30, memorySubsystem: .UMA)
        cache.attach(path, from: streamed.parameters)
        XCTAssertEqual(cache[path]?.size, resident == "large" ? sizes[resident] : nil, resident)
      }
    }
  }

  func testRemovingEverythingFreesTheWholeLimit() {
    let cache = WeightsCache(maxTotalCacheSize: 100, memorySubsystem: .UMA)
    cache["first"] = (size: 60, weights: [])
    cache.removeAll()
    XCTAssertEqual(cache.totalSize, 0)
    cache["second"] = (size: 60, weights: [])
    cache["third"] = (size: 40, weights: [])
    XCTAssertEqual(cache.count, 2)
  }

  private func fullCache() -> WeightsCache {
    let cache = WeightsCache(maxTotalCacheSize: 100, memorySubsystem: .UMA)
    cache["small"] = (size: 20, weights: [])
    cache["medium"] = (size: 30, weights: [])
    cache["large"] = (size: 50, weights: [])
    return cache
  }

  func testMakingRoomEvictsTheSmallestUntilTheMemorySuffices() {
    let cache = fullCache()
    let needed = WeightsCache.runMemory + 10
    // The limit is full, but there is memory for the next model beside the others.
    cache.makeRoom(for: "next", size: 10, availableMemory: needed) { _ in false }
    XCTAssertEqual(cache.count, 3)
    cache.makeRoom(for: "next", size: 10, availableMemory: needed - 20) { _ in false }
    XCTAssertNil(cache["small"])
    XCTAssertEqual(cache.count, 2)
    XCTAssertEqual(cache.totalSize, 80)
    // Larger than the limit: it is never cached, but it takes its memory all the same.
    cache.makeRoom(for: "next", size: 101, availableMemory: WeightsCache.runMemory + 71) {
      _ in false
    }
    XCTAssertNil(cache["medium"])
    XCTAssertEqual(cache["large"]?.size, 50)
    cache.makeRoom(for: "next", size: 10, availableMemory: 0) { _ in false }
    XCTAssertEqual(cache.count, 0)
    XCTAssertEqual(cache.totalSize, 0)
  }

  func testMakingRoomForACachedModelCountsOnlyItsRun() {
    let cache = fullCache()
    cache.makeRoom(for: "small", size: 20, availableMemory: WeightsCache.runMemory) { _ in false }
    XCTAssertEqual(cache.count, 3)
    cache.makeRoom(for: "small", size: 20, availableMemory: WeightsCache.runMemory - 1) {
      _ in false
    }
    XCTAssertEqual(cache["small"]?.size, 20)
    XCTAssertNil(cache["medium"])
    XCTAssertEqual(cache["large"]?.size, 50)
    cache.makeRoom(for: "small", size: 20, availableMemory: 0) { _ in false }
    XCTAssertEqual(cache["small"]?.size, 20)
    XCTAssertEqual(cache.count, 1)
  }

  func testMakingRoomKeepsWhatTheRunUses() {
    let cache = fullCache()
    cache.makeRoom(for: "next", size: 10, availableMemory: 0) { $0 == "small" }
    XCTAssertEqual(cache["small"]?.size, 20)
    XCTAssertEqual(cache.count, 1)
    XCTAssertEqual(cache.totalSize, 20)
  }
}
