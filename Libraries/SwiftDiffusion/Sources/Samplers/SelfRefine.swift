import Foundation
import NNC

/// Self-Refine, the predict-and-perturb sampling of "Self-Refining Video Sampling" (arXiv 2601.18577,
/// CC BY 4.0): at chosen steps the sampler re-noises its own prediction back to the step's noise level
/// and asks the model again, a few times, before taking the step. Positions whose prediction stops
/// changing (the paper's uncertainty, Eq. 10) are frozen, and a step stops early once nearly all of
/// them are. The sub-step loop follows Kijai's `sample_selfrefinevideo` (ComfyUI-KJNodes,
/// nodes/model_optimization_nodes.py, GPL-3.0): a fresh noise draw per sub-step, the certain mask as a union with the
/// previous sub-step's, 0.999 as the share that ends a step, and the frozen positions' latents and
/// predictions carried over. Partial perturbation (`perturb` < 1, keeping part of the current noise)
/// is an idea from ComfyUI-SelfRefiningSamplerPlus; its formula here is derived below, not taken from
/// that code. Two differences from KJNodes: uncertainty is the paper's mean |ΔD| over channels (L1),
/// not KJNodes' L2 norm divided by the channel count, and the loop runs inside each sampler's own
/// step (`run`), so its step math, guidance, controls and inpainting stay the sampler's. As in the
/// paper and in KJNodes (which sets `x = x_in` for every sub-step after the first), the step is then
/// taken from the refined input x_in with its prediction, not from the original x.
public enum SelfRefine {
  /// The share of certain positions after which a step stops refining (KJNodes'
  /// `certain_percentage` default). Not a setting.
  public static let earlyStopShare = 0.999

  /// Where scripted runs send one line per sub-step (`self-refine step 3 sub 2/3: certain 63.1%,
  /// max U 0.21`). Atelier sets it only for scripted runs; nil otherwise.
  nonisolated(unsafe) public static var logger: ((String) -> Void)?

  /// Which steps refine and how. Steps are the sampler's own 0-based step index over the whole
  /// schedule, inclusive, the numbering TeaCache's and Sol Attention's start steps use, so "2-4"
  /// means what it means in KJNodes' plan string.
  public struct Configuration: Equatable, Sendable {
    public let start: Int
    public let end: Int
    /// Extra model passes per refined step (KJNodes' P&P steps), at most `maxSubsteps`.
    public let substeps: Int
    /// Uncertainty below which a position counts as certain; 0 refines everything every sub-step.
    public let threshold: Double
    /// How much fresh noise replaces the current noise, (0, 1]; 1 is the paper's full re-noise.
    public let perturb: Double

    public static let maxSubsteps = 32

    /// Nil unless the settings refine something: a non-empty range from step 0 or later, at least one
    /// sub-step, a finite non-negative threshold and a finite positive perturb. Sub-steps and perturb
    /// are clamped to their maximums.
    public init?(start: Int, end: Int, substeps: Int, threshold: Double, perturb: Double) {
      guard start >= 0, end >= start, substeps >= 1, threshold.isFinite, threshold >= 0,
        perturb.isFinite, perturb > 0
      else { return nil }
      self.start = start
      self.end = end
      self.substeps = min(substeps, Self.maxSubsteps)
      self.threshold = threshold
      self.perturb = min(perturb, 1)
    }

    public func refines(step i: Int) -> Bool {
      i >= start && i <= end
    }
  }

  /// How a sampler noises a clean latent to the current level: x = denoised · D + noise · ε. Each
  /// sampler's own inpainting `qSample` at that level, with the prediction in place of `sample`.
  public struct Scale: Equatable, Sendable {
    public var denoised: Double
    public var noise: Double

    public init(denoised: Double, noise: Double) {
      self.denoised = denoised
      self.noise = noise
    }

    /// Flow matching (`.u` objective): (1 − σ) D + σ ε, as EulerASampler's and DPMPP2MSampler's
    /// inpainting `sampleAdd` and ComfyMultistepSampler's `isFlow` branch.
    public static func flow(sigma: Double) -> Scale {
      Scale(denoised: 1 - sigma, noise: sigma)
    }

    /// Variance exploding (eps, v and EDM in Karras sigmas): D + σ ε, as EulerASampler's
    /// `sample + sigma * noise`.
    public static func ve(sigma: Double) -> Scale {
      Scale(denoised: 1, noise: sigma)
    }

    /// Variance preserving: √ᾱ D + √(1 − ᾱ) ε, as DDIMSampler's inpainting `qSample`. DDIM's flow
    /// branch is `vp`'s linear form, (ᾱ, 1 − ᾱ) with ᾱ = 1 − σ, which is `flow(sigma:)`.
    public static func vp(alphaCumprod: Double) -> Scale {
      Scale(denoised: alphaCumprod.squareRoot(), noise: (1 - alphaCumprod).squareRoot())
    }
  }

  /// The perturbed input's coefficients on the current prediction D, the current latent x and fresh
  /// unit noise ε, for a sampler at scale (a, b). The current noise is ε_cur = (x − aD)/b; mixing it
  /// with fresh noise as ε_mix = k·ε_cur + p·ε, k = √(1 − p²), keeps unit variance, and
  /// x_in = aD + b·ε_mix = a(1 − k)·D + k·x + b·p·ε. p = 1 gives (a, 0, b), the paper's full re-noise,
  /// which never reads x.
  public static func perturbCoefficients(a: Double, b: Double, perturb p: Double) -> (
    denoised: Double, x: Double, noise: Double
  ) {
    let k = p >= 1 ? 0 : (1 - p * p).squareRoot()
    return (denoised: a * (1 - k), x: k, noise: b * p)
  }

  /// Which positions are certain after a sub-step: those whose uncertainty is below the threshold,
  /// and every position certain before (frozen stays frozen, KJNodes' union with
  /// `prev_certain_mask`). A threshold of 0 makes nothing newly certain.
  public enum CertainMask {
    public static func update(uncertainty: [Float], previous: [Bool]?, threshold: Double) -> (
      mask: [Bool], share: Double
    ) {
      var mask = [Bool](repeating: false, count: uncertainty.count)
      var certain = 0
      for i in 0..<uncertainty.count {
        let wasCertain = previous.map { i < $0.count && $0[i] } ?? false
        let isCertain = wasCertain || (threshold > 0 && Double(uncertainty[i]) < threshold)
        mask[i] = isCertain
        if isCertain { certain += 1 }
      }
      return (mask, uncertainty.isEmpty ? 0 : Double(certain) / Double(uncertainty.count))
    }
  }

  /// Raised by a sampler's cancellation handler, so `run` stops refinement between sub-steps
  /// (progress stays one `feedback` per step: Atelier reads a repeated last step as the end of
  /// sampling). A cancelled refinement then reports the next step once, as the loop would have;
  /// MediaGenerationKit swallows it (its feedback returns false while cancelled, without a state
  /// update) and records the cancel. Lock-protected because the handler runs on the caller's thread
  /// while the sampler runs on its own queue.
  public final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var raised = false

    public init() {}

    public func raise() {
      lock.lock()
      raised = true
      lock.unlock()
    }

    public var isRaised: Bool {
      lock.lock()
      defer { lock.unlock() }
      return raised
    }
  }

  /// What `run` needs from a latent. The loop is written once against it: the engine conforms
  /// `DynamicGraph.Tensor`, tests a CPU array.
  public protocol Latent {
    /// Σ coefficient · latent over the terms (at least one).
    static func combination(_ terms: [(Double, Self)]) -> Self
    /// Mean |self − other| over channels at each position (batch · height · width, NHWC order):
    /// the paper's uncertainty, Eq. 10.
    func meanAbsoluteDifference(to other: Self) -> [Float]
    /// `previous` where the mask is true, self elsewhere.
    func blended(withPrevious previous: Self, keepingPreviousWhere mask: [Bool]) -> Self
  }

  public enum Outcome<L: Latent> {
    /// The step's latent and model output after refinement, for the sampler's own step math.
    case refined(x: L, output: L)
    case cancelled
    case notANumber
  }

  /// Refine one step whose model was just evaluated at x. `output` is what the sampler's step math
  /// consumes (eps/v-style output for Euler A, DDIM and DPM++ 2M; the prediction itself for the
  /// ComfyUI samplers, passed as both `output` and `denoised`); `evaluate` runs the same model call at
  /// the same step on another latent and returns both (nil when cancelled). x and output are blended
  /// under one mask, which keeps D consistent because D is linear in (x, output) at a fixed σ.
  public static func run<L: Latent>(
    x: L, output: L, denoised: L, configuration: Configuration, scale: Scale,
    noise: () -> L, evaluate: (L) -> (output: L, denoised: L)?, isCancelled: () -> Bool,
    log: ((String) -> Void)?
  ) -> Outcome<L> {
    var x = x
    var output = output
    var denoised = denoised
    var certain: [Bool]? = nil
    let coefficients = perturbCoefficients(
      a: scale.denoised, b: scale.noise, perturb: configuration.perturb)
    let substeps = configuration.substeps
    for sub in 1...substeps {
      guard !isCancelled() else { return .cancelled }
      let epsilon = noise()
      // Terms with a zero coefficient are left out, so a full re-noise never reads x.
      var terms = [(Double, L)]()
      if coefficients.denoised != 0 { terms.append((coefficients.denoised, denoised)) }
      if coefficients.x != 0 { terms.append((coefficients.x, x)) }
      if coefficients.noise != 0 || terms.isEmpty { terms.append((coefficients.noise, epsilon)) }
      var xIn = L.combination(terms)
      guard let evaluated = evaluate(xIn) else { return .cancelled }
      var newOutput = evaluated.output
      var newDenoised = evaluated.denoised
      if configuration.threshold > 0 {
        let uncertainty = newDenoised.meanAbsoluteDifference(to: denoised)
        guard uncertainty.allSatisfy({ $0.isFinite }) else { return .notANumber }
        let (mask, share) = CertainMask.update(
          uncertainty: uncertainty, previous: certain, threshold: configuration.threshold)
        if mask.contains(true) {
          xIn = xIn.blended(withPrevious: x, keepingPreviousWhere: mask)
          newOutput = newOutput.blended(withPrevious: output, keepingPreviousWhere: mask)
          newDenoised = newDenoised.blended(withPrevious: denoised, keepingPreviousWhere: mask)
        }
        if let log {
          let maxU = uncertainty.max() ?? 0
          log(
            "sub \(sub)/\(substeps): certain \(String(format: "%.1f", share * 100))%, max U \(String(format: "%.3g", maxU))"
          )
        }
        x = xIn
        output = newOutput
        denoised = newDenoised
        certain = mask
        if share > earlyStopShare { break }
      } else {
        log?("sub \(sub)/\(substeps): threshold 0, refining everywhere")
        x = xIn
        output = newOutput
        denoised = newDenoised
      }
    }
    return .refined(x: x, output: output)
  }
}

extension DynamicGraph.Tensor: SelfRefine.Latent where Element: BinaryFloatingPoint {
  public static func combination(_ terms: [(Double, DynamicGraph.Tensor<Element>)])
    -> DynamicGraph.Tensor<Element>
  {
    precondition(!terms.isEmpty)
    guard terms.count > 1 else { return Float(terms[0].0) * terms[0].1 }
    var result = Functional.add(
      left: terms[0].1, right: terms[1].1, leftScalar: Float(terms[0].0),
      rightScalar: Float(terms[1].0))
    for (coefficient, latent) in terms.dropFirst(2) {
      result = Functional.add(
        left: result, right: latent, leftScalar: 1, rightScalar: Float(coefficient))
    }
    return result
  }

  /// Read back synchronously, as TeaCache's distance does.
  public func meanAbsoluteDifference(to other: DynamicGraph.Tensor<Element>) -> [Float] {
    let shape = self.shape
    let channelAxis = shape.count - 1
    let mean = Functional.abs(self - other).reduced(.mean, axis: [channelAxis]).rawValue.toCPU()
    let count = shape.reduce(1, *) / max(shape[channelAxis], 1)
    let flat = mean.reshaped(.C(count))
    return (0..<count).map { Float(flat[$0]) }
  }

  /// `previous .* m + self .* (1 − m)`, with the mask uploaded as one channel that broadcasts over
  /// the channels, as the samplers' inpainting mask does. Both masks are uploaded rather than
  /// computing 1 − m on the device: s4nnc has no scalar-minus-tensor, and the alternative
  /// `self + (previous − self) .* m` doesn't give `previous` exactly in half precision.
  public func blended(
    withPrevious previous: DynamicGraph.Tensor<Element>, keepingPreviousWhere mask: [Bool]
  ) -> DynamicGraph.Tensor<Element> {
    var dims = Array(self.shape)
    dims[dims.count - 1] = 1
    let maskShape = TensorShape(dims)
    precondition(mask.count == dims.reduce(1, *))
    let format = self.format
    let kind = self.kind
    func upload(_ values: [Element]) -> DynamicGraph.Tensor<Element> {
      let tensor = NNC.Tensor<Element>(values, kind: .CPU, format: format, shape: maskShape)
      if case .GPU(let ordinal) = kind {
        return graph.variable(tensor.toGPU(ordinal))
      }
      return graph.variable(tensor)
    }
    let keep = upload(mask.map { $0 ? 1 : 0 })
    let replace = upload(mask.map { $0 ? 0 : 1 })
    return previous .* keep + self .* replace
  }
}
