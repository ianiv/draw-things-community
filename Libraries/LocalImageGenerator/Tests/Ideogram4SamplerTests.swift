import DataModels
import Diffusion
import DiffusionUNetWrapper
import Foundation
import NNC
import WeightsCache
import XCTest

@testable import LocalImageGenerator

final class Ideogram4SamplerTests: XCTestCase {
  private var directory: URL!

  override func setUpWithError() throws {
    directory = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
      "ideogram4-sampler-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    try? FileManager.default.removeItem(at: directory)
  }

  /// A stand-in model file: only the keys the probes look for.
  private func modelFile(_ name: String, hasReferenceConditioning: Bool) -> String {
    let path = directory.appendingPathComponent(name).path
    let tensor = Tensor<Float>([1, 2, 3, 4], .CPU, .WC(2, 2))
    DynamicGraph().openStore(path) {
      $0.write("__dit__[t-input_proj-0-0]", tensor: tensor)
      if hasReferenceConditioning {
        $0.write("__dit__[t-ref_latent_proj-0-0]", tensor: tensor)
      }
    }
    return path
  }

  private func sampler(
    filePath: String, type: SamplerType = .dDIMTrailing,
    scheduler: Denoiser.Scheduler = .samplerDefault, imagePixels: Int? = 1_024 * 1_024
  ) -> any Sampler<Float, UNetWrapper<Float>> {
    LocalImageGenerator.sampler(
      from: type, isCfgEnabled: false, filePath: filePath, modifier: .kontext,
      version: .ideogram4, audioShiftRatio: 1, qkNorm: true, dualAttentionLayers: [],
      distilledGuidanceLayers: 0, activationQkScaling: [:], activationProjScaling: [:],
      activationFfnProjUpScaling: [:], activationFfnScaling: [:], usesFlashAttention: .none,
      objective: .u(conditionScale: 1_000), upcastAttention: false, externalOnDemand: false,
      injectControls: false, injectT2IAdapters: false, injectAttentionKV: false,
      injectIPAdapterLengths: [], lora: [], isGuidanceEmbedEnabled: false,
      isQuantizedModel: false, canRunLoRASeparately: false, stochasticSamplingGamma: 0.3,
      conditioning: .timestep, parameterization: .rf(.init()),
      tiledDiffusion: .init(isEnabled: false, tileSize: .init(width: 0, height: 0), tileOverlap: 0),
      teaCache: .init(coefficients: (0, 0, 0, 1, 0), steps: 0...0, threshold: 0, maxSkipSteps: 0),
      causalInference: (0, pad: 0), cfgZeroStar: .init(isEnabled: false, zeroInitSteps: 0),
      isBF16: false, weightsCache: .init(maxTotalCacheSize: 0, memorySubsystem: .UMA),
      scheduler: scheduler, imagePixels: imagePixels, of: Float.self)
  }

  private func runsLogitNormal(_ sampler: any Sampler<Float, UNetWrapper<Float>>) -> Bool {
    sampler is DDIMSampler<Float, UNetWrapper<Float>, Denoiser.LogitNormalDiscretization>
  }

  func testIdeogram46DDIMTrailingRunsItsLogitNormalSchedule() {
    let file = modelFile("ideogram_4.6_f16.ckpt", hasReferenceConditioning: true)
    let sampler = sampler(filePath: file)
    XCTAssertTrue(runsLogitNormal(sampler))
    // Step 1's scale is 1 - sigma, the second point of the 1024² schedule (0.99106).
    XCTAssertEqual(
      Double(sampler.sampleScaleFactor(at: 1, sampling: Sampling(steps: 12, shift: 1))),
      1 - 0.99106063063486349, accuracy: 1e-5)
  }

  func testOtherSamplersSchedulersAndModelsKeepTheirSchedules() {
    let ideogram46 = modelFile("ideogram_4.6_f16.ckpt", hasReferenceConditioning: true)
    let ideogram4 = modelFile("ideogram_4_f16.ckpt", hasReferenceConditioning: false)
    XCTAssertFalse(runsLogitNormal(sampler(filePath: ideogram4)))
    XCTAssertFalse(runsLogitNormal(sampler(filePath: ideogram46, type: .eulerA)))
    XCTAssertFalse(runsLogitNormal(sampler(filePath: ideogram46, scheduler: .karras)))
    XCTAssertFalse(runsLogitNormal(sampler(filePath: ideogram46, imagePixels: nil)))
  }
}

extension Ideogram4SamplerTests {
  func testScheduleRuleMatchesTheSamplerItPicks() {
    let ideogram46 = modelFile("ideogram_4.6_f16.ckpt", hasReferenceConditioning: true)
    let ideogram4 = modelFile("ideogram_4_f16.ckpt", hasReferenceConditioning: false)
    let cases: [(String, SamplerType, Denoiser.Scheduler)] = [
      (ideogram46, .dDIMTrailing, .samplerDefault), (ideogram4, .dDIMTrailing, .samplerDefault),
      (ideogram46, .eulerA, .samplerDefault), (ideogram46, .dDIMTrailing, .karras),
    ]
    for (file, type, scheduler) in cases {
      XCTAssertEqual(
        LocalImageGenerator.usesIdeogram4_6Schedule(
          version: .ideogram4, sampler: type, scheduler: scheduler, filePath: file),
        runsLogitNormal(sampler(filePath: file, type: type, scheduler: scheduler)))
    }
    XCTAssertFalse(
      LocalImageGenerator.usesIdeogram4_6Schedule(
        version: .flux1, sampler: .dDIMTrailing, scheduler: .samplerDefault, filePath: ideogram46))
  }
}
