import Foundation
import WeightsCache
import XCTest

@testable import LocalImageGenerator

final class WeightsRoomTests: XCTestCase {
  private let gibibyte: UInt64 = 1_024 * 1_024 * 1_024
  private var directory: URL!

  override func setUpWithError() throws {
    directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    try FileManager.default.removeItem(at: directory)
  }

  /// A sparse file of that many bytes, which takes no space.
  private func file(_ name: String, size: UInt64) throws -> String {
    let url = directory.appendingPathComponent(name)
    XCTAssertTrue(FileManager.default.createFile(atPath: url.path, contents: nil))
    let handle = try FileHandle(forWritingTo: url)
    try handle.truncate(atOffset: size)
    try handle.close()
    return url.path
  }

  private func cache(_ entries: [String: UInt64]) -> WeightsCache {
    let cache = WeightsCache(maxTotalCacheSize: 64 * gibibyte, memorySubsystem: .UMA)
    for (key, size) in entries {
      cache[key] = (size: size * gibibyte, weights: [])
    }
    return cache
  }

  /// A model that merges a LoRA is never cached, so each of its runs looks like a new model's.
  func testKeepsTheRunsOwnEntriesAndASharedTextEncoder() throws {
    let model = try file("model.ckpt", size: 17 * gibibyte)
    let encoder = directory.appendingPathComponent("encoder.ckpt").path
    let refiner = directory.appendingPathComponent("refiner.ckpt").path
    let own = [
      encoder: 8, "\(encoder):[vision_model]": 1, "\(model):[fixed]": 1, "\(model):[fixed]:ref": 1,
      refiner: 5,
    ] as [String: UInt64]
    let other = directory.appendingPathComponent("other.ckpt").path
    let weightsCache = cache(own.merging([other: 12, "\(other):[fixed]": 1]) { $1 })
    WeightsRoom.make(
      for: model, suffix: "", otherFilePaths: [encoder, refiner], in: weightsCache,
      availableMemory: 0)
    for (key, size) in own {
      XCTAssertEqual(weightsCache[key]?.size, size * gibibyte, key)
    }
    XCTAssertEqual(weightsCache.count, own.count)
  }

  func testEvictsTheDenoiserCachedForTheOtherTeaCacheSetting() throws {
    let model = try file("model.ckpt", size: gibibyte)
    for (suffix, stale) in [("", ":[teacache]"), (":[teacache]", "")] {
      let weightsCache = cache([model + suffix: 14, model + stale: 13, "\(model):[fixed]": 1])
      WeightsRoom.make(
        for: model, suffix: suffix, otherFilePaths: [], in: weightsCache, availableMemory: 0)
      XCTAssertNotNil(weightsCache[model + suffix])
      XCTAssertNil(weightsCache[model + stale])
      XCTAssertNotNil(weightsCache["\(model):[fixed]"])
    }
  }

  func testMeasuresTheModelBehindALinkWithItsExternalStore() throws {
    _ = try file("model.ckpt", size: gibibyte)
    _ = try file("model.ckpt-tensordata", size: 20 * gibibyte)
    let link = directory.appendingPathComponent("link.ckpt")
    for suffix in ["", "-tensordata"] {
      try FileManager.default.createSymbolicLink(
        atPath: link.path + suffix,
        withDestinationPath: directory.appendingPathComponent("model.ckpt").path + suffix)
    }
    let needed = 21 * gibibyte + WeightsCache.runMemory
    for (available, count) in [(needed, 1), (needed - 1, 0)] {
      let weightsCache = cache(["other": 10])
      WeightsRoom.make(
        for: link.path, suffix: "", otherFilePaths: [], in: weightsCache,
        availableMemory: available)
      XCTAssertEqual(weightsCache.count, count)
    }
  }
}
