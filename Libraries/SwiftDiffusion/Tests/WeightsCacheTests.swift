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
}
