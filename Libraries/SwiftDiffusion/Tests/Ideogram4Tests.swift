import Diffusion
import Foundation
import NNC
import XCTest

/// Expected values come from the reference formulas (ideogram4.6 scheduler.py,
/// pipeline_ideogram4_6.py) computed in plain Python with `statistics.NormalDist().inv_cdf` for
/// ndtri, the step points rounded to float32 as `torch.linspace` makes them.
final class Ideogram4Tests: XCTestCase {
  private func sigmas(width: Int, height: Int, steps: Int = 12) -> [Double] {
    Denoiser.LogitNormalDiscretization.sigmas(
      steps: steps,
      mean: Denoiser.LogitNormalDiscretization.ideogram4_6Mean(pixels: width * height),
      std: Denoiser.LogitNormalDiscretization.ideogram4_6Std)
  }

  func testLogitNormalSigmasAt1024() {
    let expected = [
      0.9998766054240138, 0.99106063063486349, 0.9775393121807826, 0.95747369930673731,
      0.92862187196559931, 0.88795667870493034, 0.83153895216998086, 0.75456506816512059,
      0.65190813463719421, 0.5197326588872615, 0.35890385727895668, 0.18017487337970595,
      0.00055277863692360096,
    ]
    let actual = sigmas(width: 1_024, height: 1_024)
    XCTAssertEqual(actual.count, expected.count)
    for (a, e) in zip(actual, expected) {
      XCTAssertEqual(a, e, accuracy: 1e-6)
    }
  }

  func testLogitNormalSigmasAt2048() {
    let expected = [
      0.9998766054240138, 0.99366231747073741, 0.98401272169319964, 0.96955009052646235,
      0.94845033560811709, 0.91808523301464395, 0.87469748707563777, 0.81300923472358799,
      0.72591821677200208, 0.6048094133159817, 0.44187613853854824, 0.23711002092612654,
      0.00055277863692360096,
    ]
    let actual = sigmas(width: 2_048, height: 2_048)
    XCTAssertEqual(actual.count, expected.count)
    for (a, e) in zip(actual, expected) {
      XCTAssertEqual(a, e, accuracy: 1e-6)
    }
  }

  func testAlphasCumprodAndShift() {
    let mean = Denoiser.LogitNormalDiscretization.ideogram4_6Mean(pixels: 1_024 * 1_024)
    let discretization = Denoiser.LogitNormalDiscretization(
      .rf(.init()), objective: .u(conditionScale: 1_000), mean: mean,
      std: Denoiser.LogitNormalDiscretization.ideogram4_6Std)
    let sigmas = sigmas(width: 1_024, height: 1_024)
    let native = discretization.alphasCumprod(steps: 12, shift: 1)
    for (alpha, sigma) in zip(native, sigmas) {
      XCTAssertEqual(alpha, 1 - sigma, accuracy: 1e-12)
    }
    let shifted = discretization.alphasCumprod(steps: 12, shift: 3)
    for (alpha, sigma) in zip(shifted, sigmas) {
      XCTAssertEqual(alpha, 1 - 3 * sigma / (1 + 2 * sigma), accuracy: 1e-12)
    }
    // The flow timestep the fixed encoder embeds as 1 - t / 1000 is the reference's flow time.
    XCTAssertEqual(
      Double(discretization.timestep(for: native[1])) / 1_000, sigmas[1], accuracy: 1e-6)
  }

  /// Rows are the output image, then the references, then the text. Reference k's token at row
  /// i, column j sits at (T + o_k, T + o_k + i, T + o_k + j) (pipeline_ideogram4_6.py
  /// `_reference_position_ids`), with o_0 = 0 and o_(k+1) = o_k + 1 + max(height_k, width_k).
  func testRotaryRowsForOutputReferencesAndText() {
    let grids = [(height: 2, width: 3), (height: 4, width: 1)]
    let rotary = Ideogram4RotaryPositionEmbedding(
      textLength: 5, gridHeight: 2, gridWidth: 2, referenceSizes: grids, referencePosition: 5,
      of: Float.self)
    XCTAssertEqual(rotary.shape[1], 4 + 10 + 5)
    func check(
      _ row: Int, _ k: Int, _ position: Int, file: StaticString = #filePath, line: UInt = #line
    ) {
      let raw = Double(position) / pow(5_000_000, Double(k * 2) / 256)
      XCTAssertEqual(
        Double(rotary[0, row, 0, k * 2]), cos(raw), accuracy: 1e-5, file: file, line: line)
      XCTAssertEqual(
        Double(rotary[0, row, 0, k * 2 + 1]), sin(raw), accuracy: 1e-5, file: file, line: line)
    }
    // Output token (y 1, x 0) after the image offset: t at k 0 and from k 60, h at k 1, w at k 2.
    check(2, 0, 65_536)
    check(2, 61, 65_536)
    check(2, 1, 65_537)
    check(2, 2, 65_536)
    // First reference's token (1, 2) is at (5, 6, 7).
    check(4 + 5, 0, 5)
    check(4 + 5, 1, 6)
    check(4 + 5, 2, 7)
    // Second reference's third token, (9, 11, 9).
    let row = 4 + 6 + 2
    check(row, 0, 9)
    check(row, 1, 11)
    check(row, 2, 9)
    check(row, 58, 11)
    check(row, 59, 9)
    check(row, 60, 9)
    // Text token 3 is at (3, 3, 3).
    for k in [0, 1, 2, 100] {
      check(4 + 10 + 3, k, 3)
    }
    // Without references the table is the 4.0 one: the output image, then the text.
    let plain = Ideogram4RotaryPositionEmbedding(
      textLength: 5, gridHeight: 2, gridWidth: 2, referenceSizes: [], referencePosition: 5,
      of: Float.self)
    XCTAssertEqual(plain.shape[1], 9)
    for c in 0..<256 {
      for r in 0..<4 {
        XCTAssertEqual(plain[0, r, 0, c], rotary[0, r, 0, c])
      }
      for r in 0..<5 {
        XCTAssertEqual(plain[0, 4 + r, 0, c], rotary[0, 4 + 10 + r, 0, c])
      }
    }
  }

  func testReferenceTokensPackPatchesRowColumnChannel() {
    let graph = DynamicGraph()
    let channels = 3
    let height = 8
    let width = 12
    var latent = Tensor<Float>(.CPU, .NHWC(1, height, width, channels))
    for y in 0..<height {
      for x in 0..<width {
        for c in 0..<channels {
          latent[0, y, x, c] = Float(y * 10_000 + x * 100 + c)
        }
      }
    }
    let tokens = Ideogram4ReferenceTokens(graph.variable(latent)).rawValue
    XCTAssertEqual(Array(tokens.shape), [2 * 3, 16 * channels])
    for gy in 0..<2 {
      for gx in 0..<3 {
        for py in 0..<4 {
          for px in 0..<4 {
            for c in 0..<channels {
              XCTAssertEqual(
                tokens[gy * 3 + gx, (py * 4 + px) * channels + c],
                Float((gy * 4 + py) * 10_000 + (gx * 4 + px) * 100 + c))
            }
          }
        }
      }
    }
  }

  func testReferenceSize() {
    let cases: [((Int, Int), (Int, Int))] = [
      ((1_024, 1_024), (1_024, 1_024)), ((1_000, 777), (992, 768)),
      ((5_000, 5_000), (4_096, 4_096)), ((8_192, 2_048), (8_192, 2_048)),
      ((20, 4_000), (32, 4_000)), ((4_097, 4_096), (4_096, 4_064)),
    ]
    for (input, output) in cases {
      let size = Ideogram4ReferenceSize(width: input.0, height: input.1)
      XCTAssertEqual(size.width, output.0, "\(input)")
      XCTAssertEqual(size.height, output.1, "\(input)")
    }
  }

  /// A 4.6 file keeps the reference indicator under its own name or the DiT parameter's; both
  /// load into `Ideogram4Fixed`'s parameter through `Ideogram4FixedStoreName`.
  func testReferenceIndicatorLoadsUnderEitherName() throws {
    let directory = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
      "ideogram4-indicator-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let table = Tensor<Float>((0..<16).map { Float($0) }, .CPU, .WC(2, 8))
    for storedByName in [true, false] {
      let path = directory.appendingPathComponent("ideogram_4.6_\(storedByName).ckpt").path
      let graph = DynamicGraph()
      graph.openStore(path) {
        $0.write(
          storedByName
            ? "reference_indicator_embedding" : "__dit__[t-reference_indicator_embedding-0-0]",
          tensor: table)
      }
      let indicator = Parameter<Float>(.CPU, .WC(2, 8), name: "reference_indicator_embedding")
      let input = Input()
      let model = Model([input], [input + indicator])
      let zeros = graph.variable(.CPU, .WC(2, 8), of: Float.self)
      zeros.full(0)
      model.compile(inputs: zeros)
      var storesByName: Bool? = nil
      graph.openStore(path, flags: .readOnly) { store in
        let byName = Ideogram4StoresReferenceIndicatorByName(store)
        storesByName = byName
        store.read("dit", model: model) { name, _, _, _ in
          if let storeName = Ideogram4FixedStoreName(
            name, storesReferenceIndicatorByName: byName)
          {
            return .continue(storeName)
          }
          return .continue(name)
        }
      }
      XCTAssertEqual(storesByName, storedByName)
      let output = model(inputs: zeros)[0].as(of: Float.self).rawValue
      for i in 0..<2 {
        for j in 0..<8 {
          XCTAssertEqual(output[i, j], Float(i * 8 + j), "stored by name: \(storedByName)")
        }
      }
    }
    XCTAssertEqual(
      Ideogram4FixedStoreName(
        "__dit__[t-indicator_embedding-0-0]", storesReferenceIndicatorByName: false),
      "indicator_embedding")
    XCTAssertNil(
      Ideogram4FixedStoreName("__dit__[t-input_proj-0-0]", storesReferenceIndicatorByName: true))
  }

  func testCfgIsOffForIdeogram4_6() {
    XCTAssertFalse(
      isCfgEnabled(
        textGuidanceScale: 4, imageGuidanceScale: 1, startFrameCfg: 1, version: .ideogram4_6,
        modifier: .kontext))
    XCTAssertFalse(
      isCfgEnabled(
        textGuidanceScale: 4, imageGuidanceScale: 1, startFrameCfg: 1, version: .ideogram4_6,
        modifier: .none))
    XCTAssertTrue(
      isCfgEnabled(
        textGuidanceScale: 4, imageGuidanceScale: 1, startFrameCfg: 1, version: .ideogram4,
        modifier: .none))
  }
}
