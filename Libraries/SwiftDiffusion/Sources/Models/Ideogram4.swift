import DiffusionMappings
import Foundation
import NNC

let Ideogram4ConditionCount = 3 + 34 * 4 + 1

func Ideogram4HasUnconditionalDiT(graph: DynamicGraph, filePath: String) -> Bool {
  var hasUnconditionalDiT = false
  graph.openStore(
    filePath, flags: .readOnly, externalStore: TensorData.externalStore(filePath: filePath)
  ) { store in
    hasUnconditionalDiT =
      store.read(like: "__unconditional_dit__[t-input_proj-0-0]") != nil
  }
  return hasUnconditionalDiT
}

private let ideogram4ReferenceConditioningLock = NSLock()
nonisolated(unsafe) private var ideogram4ReferenceConditioningCache = [String: Bool]()

/// Whether the file is Ideogram 4.6 dev: the 4.0 transformer plus a reference latent projection
/// and a reference indicator embedding (modeling_ideogram4_6.py `Ideogram4_6Transformer`). Both
/// share `.ideogram4`, so the graph, the sampler and the importer tell them apart by this. Cached
/// per path and modification date, as samplers and encoders ask on every run. Reads only the
/// tensor's metadata, so quantized and external-store files answer too.
public func Ideogram4HasReferenceConditioning(graph: DynamicGraph, filePath: String) -> Bool {
  let modified =
    (try? FileManager.default.attributesOfItem(atPath: filePath)[.modificationDate] as? Date)?
    .timeIntervalSince1970 ?? 0
  let key = "\(filePath)@\(modified)"
  ideogram4ReferenceConditioningLock.lock()
  let cached = ideogram4ReferenceConditioningCache[key]
  ideogram4ReferenceConditioningLock.unlock()
  if let cached { return cached }
  var hasReferenceConditioning = false
  graph.openStore(
    filePath, flags: .readOnly, externalStore: TensorData.externalStore(filePath: filePath)
  ) { store in
    hasReferenceConditioning = store.read(like: "__dit__[t-ref_latent_proj-0-0]") != nil
  }
  ideogram4ReferenceConditioningLock.lock()
  ideogram4ReferenceConditioningCache[key] = hasReferenceConditioning
  ideogram4ReferenceConditioningLock.unlock()
  return hasReferenceConditioning
}

public func Ideogram4TimeEmbedding<FloatType: TensorNumeric & BinaryFloatingPoint>(
  timestep: Float, dim: Int = 4_608, of dataType: FloatType.Type = FloatType.self
) -> Tensor<FloatType> {
  precondition(dim % 2 == 0)
  let half = dim / 2
  var embedding = Tensor<FloatType>(.CPU, .WC(1, dim))
  for i in 0..<half {
    let value = 10_000 * timestep * exp(-log(Float(10_000)) * Float(i) / Float(half - 1))
    embedding[0, i] = FloatType(sin(value))
    embedding[0, i + half] = FloatType(cos(value))
  }
  return embedding
}

/// The (t, h, w) rotary positions of reference tokens that follow `textLength` text tokens,
/// pipeline_ideogram4_6.py `_reference_position_ids`: reference k's token at row i, column j sits
/// at (T + o_k, T + o_k + i, T + o_k + j), where o_0 = 0 and each reference starts one past the
/// previous one's block, o_(k+1) = o_k + 1 + max(height_k, width_k), as Qwen-VL mRoPE places
/// images after a vision-start token each. Row-major within each reference, references in order.
public func Ideogram4ReferencePositionIDs(
  textLength: Int, referenceGrids: [(height: Int, width: Int)]
) -> [(t: Int, h: Int, w: Int)] {
  var positions = [(t: Int, h: Int, w: Int)]()
  positions.reserveCapacity(referenceGrids.reduce(0) { $0 + $1.height * $1.width })
  var offset = textLength
  for grid in referenceGrids {
    for i in 0..<grid.height {
      for j in 0..<grid.width {
        positions.append((t: offset, h: offset + i, w: offset + j))
      }
    }
    offset += 1 + max(grid.height, grid.width)
  }
  return positions
}

/// Rotary rows for the DiT's token order: the image tokens, then the text tokens, then the
/// reference tokens of Ideogram 4.6 dev (`Ideogram4ReferencePositionIDs`). Attention is full and
/// position only enters through these rows, so the order differs from the reference pipeline's
/// [text][references][image] without changing the result. The 256-dimension head rotates 128
/// frequency pairs; the first 60 interleave the three axes (h at k % 3 == 1, w at k % 3 == 2,
/// modeling_ideogram4_6.py `Ideogram4_6MRoPE`) and the rest take t.
public func Ideogram4RotaryPositionEmbedding<FloatType: TensorNumeric & BinaryFloatingPoint>(
  textLength: Int, gridHeight: Int, gridWidth: Int,
  referenceGrids: [(height: Int, width: Int)] = [], of dataType: FloatType.Type = FloatType.self
) -> Tensor<FloatType> {
  let headDim = 256
  let half = headDim / 2
  let theta: Double = 5_000_000
  let imagePositionOffset = 65_536
  let imageLength = gridHeight * gridWidth
  let referencePositions = Ideogram4ReferencePositionIDs(
    textLength: textLength, referenceGrids: referenceGrids)
  var rotary = Tensor<FloatType>(
    .CPU, .NHWC(1, imageLength + textLength + referencePositions.count, 1, headDim))
  func fill(_ row: Int, t: Int, h: Int, w: Int) {
    for k in 0..<half {
      let position: Int
      if k < 60 && k % 3 == 1 {
        position = h
      } else if k < 60 && k % 3 == 2 {
        position = w
      } else {
        position = t
      }
      let angle = Double(position) / pow(theta, Double(k * 2) / Double(headDim))
      rotary[0, row, 0, k * 2] = FloatType(cos(angle))
      rotary[0, row, 0, k * 2 + 1] = FloatType(sin(angle))
    }
  }
  for y in 0..<gridHeight {
    for x in 0..<gridWidth {
      fill(
        y * gridWidth + x, t: imagePositionOffset, h: imagePositionOffset + y,
        w: imagePositionOffset + x)
    }
  }
  for i in 0..<textLength {
    fill(imageLength + i, t: i, h: i, w: i)
  }
  for (i, position) in referencePositions.enumerated() {
    fill(imageLength + textLength + i, t: position.t, h: position.h, w: position.w)
  }
  return rotary
}

/// The size a reference image is encoded at, pipeline_ideogram4_6.py `_snap_reference_size`:
/// scaled down (never up) to at most 4096² pixels, then each side truncated to a multiple of 32
/// pixels (one reference token covers 32 x 32), at least 32.
public func Ideogram4ReferenceSize(width: Int, height: Int) -> (width: Int, height: Int) {
  let maxPixels = Double(4_096 * 4_096)
  let scale = min(1, (maxPixels / Double(max(width * height, 1))).squareRoot())
  let snappedWidth = max(32, Int(Double(width) * scale) / 32 * 32)
  let snappedHeight = max(32, Int(Double(height) * scale) / 32 * 32)
  return (width: snappedWidth, height: snappedHeight)
}

/// One reference image's tokens from its scaled latent ([1, 4 gh, 4 gw, C], after
/// `FirstStage.scale`): each 4 x 4 patch becomes one token of 16 C values ordered (row, column,
/// channel), channel fastest, giving [gh * gw, 16 C]. pipeline_ideogram4_6.py
/// `_encode_reference_image` packs the reference the same way.
public func Ideogram4ReferenceTokens<FloatType: TensorNumeric & BinaryFloatingPoint>(
  _ latent: DynamicGraph.Tensor<FloatType>
) -> DynamicGraph.Tensor<FloatType> {
  let shape = latent.shape
  precondition(shape.count == 4 && shape[0] == 1 && shape[1] % 4 == 0 && shape[2] % 4 == 0)
  let gridHeight = shape[1] / 4
  let gridWidth = shape[2] / 4
  let channels = shape[3]
  // Each patch row's 4 pixels x C channels are already contiguous, so a 4-dimension permute does.
  // The latent is copied first: `FirstStage.scale` returns an alias, and reshaping an alias to
  // another shape of the same rank keeps its strides, which the permute's alias then refuses.
  return latent.copied().reshaped(.NHWC(gridHeight, 4, gridWidth, 4 * channels))
    .permuted(0, 2, 1, 3).contiguous().reshaped(.WC(gridHeight * gridWidth, 16 * channels))
}

public func Ideogram4IndicatorIDs(textLength: Int, imageLength: Int) -> Tensor<Int32> {
  var indicator = Tensor<Int32>(.CPU, .C(textLength + imageLength))
  for i in 0..<textLength {
    indicator[i] = 0
  }
  for i in textLength..<(textLength + imageLength) {
    indicator[i] = 1
  }
  return indicator
}

private func Ideogram4Attention(
  prefix: String, batchSize: Int, tokenLength: Int, imageLength: Int, contextBlockPreOnly: Bool,
  usesFlashAttention: FlashAttentionLevel
) -> (ModelWeightMapper, Model) {
  precondition(!contextBlockPreOnly || imageLength <= tokenLength)
  let queryLength = contextBlockPreOnly ? imageLength : tokenLength
  let x = Input()
  let rot = Input()
  let q = Dense(count: 4_608, noBias: true, name: "q")
  let k = Dense(count: 4_608, noBias: true, name: "k")
  let v = Dense(count: 4_608, noBias: true, name: "v")
  let queryIn: Model.IO =
    contextBlockPreOnly
    ? x.reshaped([batchSize, queryLength, 4_608], strides: [tokenLength * 4_608, 4_608, 1])
      .contiguous() : x
  var queries = q(queryIn).reshaped([batchSize, queryLength, 18, 256])
  let normQ = RMSNorm(epsilon: 1e-5, axis: [3], name: "norm_q")
  queries = normQ(queries)
  var keys = k(x).reshaped([batchSize, tokenLength, 18, 256])
  let normK = RMSNorm(epsilon: 1e-5, axis: [3], name: "norm_k")
  keys = normK(keys)
  let values = v(x).reshaped([batchSize, tokenLength, 18, 256])
  keys = Functional.cmul(left: keys, right: rot)
  let queryRot: Model.IO =
    contextBlockPreOnly
    ? rot.reshaped(
      [1, queryLength, 1, 256],
      strides: [
        tokenLength * 256, 256, 256, 1,
      ]) : rot
  queries = Functional.cmul(left: queries, right: queryRot)
  var out: Model.IO
  switch usesFlashAttention {
  case .none:
    let transposedKeys = keys.permuted(0, 2, 1, 3)
    let transposedQueries = ((1.0 / Float(256).squareRoot()) * queries).permuted(0, 2, 1, 3)
    let transposedValues = values.permuted(0, 2, 1, 3)
    var dot = Matmul(transposeB: (2, 3))(transposedQueries, transposedKeys)
    dot = dot.reshaped([batchSize * 18 * queryLength, tokenLength])
    dot = dot.softmax()
    dot = dot.reshaped([batchSize, 18, queryLength, tokenLength])
    out = dot * transposedValues
    out = out.reshaped([batchSize, 18, queryLength, 256]).transposed(1, 2).reshaped([
      batchSize, queryLength, 4_608,
    ])
  case .scale1:
    let scaledDotProductAttention = ScaledDotProductAttention(scale: 1, flags: [.Float16])
    out = scaledDotProductAttention(
      (1.0 / Float(256).squareRoot()) * queries, keys, values
    ).reshaped([batchSize, queryLength, 4_608])
  case .scaleMerged, .quantized:
    let scaledDotProductAttention = ScaledDotProductAttention(
      scale: 1.0 / Float(256).squareRoot(), useHadamard: true,
      flags: usesFlashAttention == .quantized ? [.Int8] : [.Float16])
    out = scaledDotProductAttention(queries, keys, values).reshaped([
      batchSize, queryLength, 4_608,
    ])
  }
  let o = Dense(count: 4_608, noBias: true, name: "o")
  out = o(out)
  let mapper: ModelWeightMapper = { format in
    var mapping = ModelWeightMapping()
    switch format {
    case .generativeModels:
      // The packed official QKV tensor stores interleaved Q/K slices and a plain V slice.
      mapping["\(prefix).attention.qkv.weight"] = ModelWeightElement(
        [q.weight.name, k.weight.name, v.weight.name], offsets: [0, 4_608, 9_216],
        interleavedIndices: [0, 1], numberOfHeads: 18, headDimension: 256)
      mapping["\(prefix).attention.o.weight"] = [o.weight.name]
    case .diffusers:
      mapping["\(prefix).attention.to_q.weight"] = ModelWeightElement(
        [q.weight.name], interleavedIndices: [0], numberOfHeads: 18, headDimension: 256)
      mapping["\(prefix).attention.to_k.weight"] = ModelWeightElement(
        [k.weight.name], interleavedIndices: [0], numberOfHeads: 18, headDimension: 256)
      mapping["\(prefix).attention.to_v.weight"] = [v.weight.name]
      mapping["\(prefix).attention.to_out.0.weight"] = [o.weight.name]
    }
    mapping["\(prefix).attention.norm_q.weight"] = ModelWeightElement(
      [normQ.weight.name], interleavedIndices: [0], numberOfHeads: 1, headDimension: 256)
    mapping["\(prefix).attention.norm_k.weight"] = ModelWeightElement(
      [normK.weight.name], interleavedIndices: [0], numberOfHeads: 1, headDimension: 256)
    return mapping
  }
  return (mapper, Model([x, rot], [out]))
}

private func Ideogram4MLP(prefix: String) -> (ModelWeightMapper, Model) {
  let x = Input()
  let w1 = Dense(count: 12_288, noBias: true, name: "w1")
  let w3 = Dense(count: 12_288, noBias: true, name: "w3")
  let w2 = Dense(count: 4_608, noBias: true, name: "w2")
  let out = w2(Functional.swishMul(value: w3(x), gate: w1(x)))
  let mapper: ModelWeightMapper = { _ in
    var mapping = ModelWeightMapping()
    mapping["\(prefix).feed_forward.w1.weight"] = [w1.weight.name]
    mapping["\(prefix).feed_forward.w2.weight"] = [w2.weight.name]
    mapping["\(prefix).feed_forward.w3.weight"] = [w3.weight.name]
    return mapping
  }
  return (mapper, Model([x], [out]))
}

private func Ideogram4Block(
  prefix: String, batchSize: Int, tokenLength: Int, imageLength: Int, contextBlockPreOnly: Bool,
  usesFlashAttention: FlashAttentionLevel
) -> (ModelWeightMapper, Model) {
  let x = Input()
  let rot = Input()
  let scaleMSA = Input()
  let gateMSA = Input()
  let scaleMLP = Input()
  let gateMLP = Input()

  let attentionNorm1 = RMSNorm(epsilon: 1e-5, axis: [2], name: "attention_norm1")
  let attnIn = attentionNorm1(x).to(.Float16) .* scaleMSA
  let (attentionMapper, attention) = Ideogram4Attention(
    prefix: prefix, batchSize: batchSize, tokenLength: tokenLength, imageLength: imageLength,
    contextBlockPreOnly: contextBlockPreOnly, usesFlashAttention: usesFlashAttention)
  let attentionNorm2 = RMSNorm(epsilon: 1e-5, axis: [2], name: "attention_norm2")
  let xIn: Model.IO =
    contextBlockPreOnly
    ? x.reshaped([batchSize, imageLength, 4_608], strides: [tokenLength * 4_608, 4_608, 1])
      .contiguous() : x
  var out = xIn + (attentionNorm2(attention(attnIn, rot)) .* gateMSA).to(of: xIn)
  let ffnNorm1 = RMSNorm(epsilon: 1e-5, axis: [2], name: "ffn_norm1")
  let (mlpMapper, mlp) = Ideogram4MLP(prefix: prefix)
  let ffnNorm2 = RMSNorm(epsilon: 1e-5, axis: [2], name: "ffn_norm2")
  out = out + (ffnNorm2(mlp(ffnNorm1(out).to(.Float16) .* scaleMLP)) .* gateMLP).to(of: out)
  let mapper: ModelWeightMapper = { format in
    var mapping = ModelWeightMapping()
    mapping.merge(attentionMapper(format)) { v, _ in v }
    mapping.merge(mlpMapper(format)) { v, _ in v }
    mapping["\(prefix).attention_norm1.weight"] = [attentionNorm1.weight.name]
    mapping["\(prefix).attention_norm2.weight"] = [attentionNorm2.weight.name]
    mapping["\(prefix).ffn_norm1.weight"] = [ffnNorm1.weight.name]
    mapping["\(prefix).ffn_norm2.weight"] = [ffnNorm2.weight.name]
    return mapping
  }
  return (mapper, Model([x, rot, scaleMSA, gateMSA, scaleMLP, gateMLP], [out]))
}

private func Ideogram4BlockFixed(prefix: String) -> (ModelWeightMapper, Model) {
  let adaln = Input()
  let adaLNs = (0..<4).map { Dense(count: 4_608, name: "ada_ln_\($0)") }
  let scaleMSA = 1 + adaLNs[0](adaln)
  let gateMSA = adaLNs[1](adaln).tanh()
  let scaleMLP = 1 + adaLNs[2](adaln)
  let gateMLP = adaLNs[3](adaln).tanh()
  let mapper: ModelWeightMapper = { _ in
    var mapping = ModelWeightMapping()
    mapping["\(prefix).adaln_modulation.weight"] = ModelWeightElement(
      adaLNs.map { $0.weight.name }, offsets: [0, 4_608, 9_216, 13_824])
    mapping["\(prefix).adaln_modulation.bias"] = ModelWeightElement(
      adaLNs.map { $0.bias.name }, offsets: [0, 4_608, 9_216, 13_824])
    return mapping
  }
  return (mapper, Model([adaln], [scaleMSA, gateMSA, scaleMLP, gateMLP]))
}

/// The conditions every DiT step shares: the context (text, then Ideogram 4.6 dev's reference
/// tokens), the image indicator, each block's modulations and the final scale.
///
/// Inputs, in order: text features [B, T, 13 * 4096] and text indicator ids (T zeros), when
/// `hasTextConditioning`; the image indicator ids (I ones); for 4.6 (`hasReferenceConditioning`)
/// the image's reference indicator ids (I zeros); with `hasReferences`, the reference tokens
/// [B, R, 512] (`Ideogram4ReferenceTokens`), their reference indicator ids (R ones) and their
/// image indicator ids (R zeros); then the timestep embeddings.
///
/// 4.6 sums both indicator embeddings into every token (modeling_ideogram4_6.py
/// `Ideogram4_6Transformer.forward`): `embed_image_indicator` is 1 on output tokens and 0
/// elsewhere, `reference_latent_indicator` 1 on reference tokens and 0 elsewhere, so text-to-image
/// runs need the second embedding too. Reference tokens go through `ref_latent_proj` and follow
/// the text in the context.
public func Ideogram4Fixed(
  timesteps: Int, hasTextConditioning: Bool = true, hasReferenceConditioning: Bool = false,
  hasReferences: Bool = false
) -> (
  ModelWeightMapper, Model
) {
  precondition(timesteps > 0)
  precondition(!hasReferences || (hasReferenceConditioning && hasTextConditioning))
  let imageIndicatorIDs = Input()
  let tEmbed = Input()

  let indicatorEmbedding = Embedding(
    FloatType.self, vocabularySize: 2, embeddingSize: 4_608, name: "indicator_embedding")
  let referenceIndicatorEmbedding: Embedding? =
    hasReferenceConditioning
    ? Embedding(
      FloatType.self, vocabularySize: 2, embeddingSize: 4_608,
      name: "reference_indicator_embedding") : nil
  let referenceProj: Dense? = hasReferences ? Dense(count: 4_608, name: "ref_latent_proj") : nil
  let llmNorm = RMSNorm(epsilon: 1e-6, axis: [2], name: "llm_cond_norm")
  let llmProj = Dense(count: 4_608, name: "llm_cond_proj")
  var imageIndicator = indicatorEmbedding(imageIndicatorIDs)
  let imageReferenceIndicatorIDs: Input? = hasReferenceConditioning ? Input() : nil
  if let referenceIndicatorEmbedding, let imageReferenceIndicatorIDs {
    imageIndicator = imageIndicator + referenceIndicatorEmbedding(imageReferenceIndicatorIDs)
  }

  var inputs: [Model.IO]
  var outs: [Model.IO]
  if hasTextConditioning {
    let textFeatures = Input()
    let textIndicatorIDs = Input()
    var textIndicator = indicatorEmbedding(textIndicatorIDs)
    if let referenceIndicatorEmbedding {
      textIndicator = textIndicator + referenceIndicatorEmbedding(textIndicatorIDs)
    }
    var textOut = llmProj(llmNorm(textFeatures)) + textIndicator.reshaped([1, -1, 4_608])
    inputs = [textFeatures, textIndicatorIDs, imageIndicatorIDs]
    if let imageReferenceIndicatorIDs {
      inputs.append(imageReferenceIndicatorIDs)
    }
    if let referenceProj, let referenceIndicatorEmbedding {
      let referenceTokens = Input()
      let referenceIndicatorIDs = Input()
      let referenceImageIndicatorIDs = Input()
      let referenceIndicator =
        referenceIndicatorEmbedding(referenceIndicatorIDs)
        + indicatorEmbedding(referenceImageIndicatorIDs)
      let referenceOut =
        referenceProj(referenceTokens) + referenceIndicator.reshaped([1, -1, 4_608])
      textOut = Functional.concat(axis: 1, textOut, referenceOut)
      inputs += [referenceTokens, referenceIndicatorIDs, referenceImageIndicatorIDs]
    }
    inputs.append(tEmbed)
    outs = [textOut, imageIndicator]
  } else {
    inputs = [imageIndicatorIDs]
    if let imageReferenceIndicatorIDs {
      inputs.append(imageReferenceIndicatorIDs)
    }
    inputs.append(tEmbed)
    outs = [imageIndicator]
  }

  let tMlpIn = Dense(count: 4_608, name: "t_embedding_mlp_in")
  let tMlpOut = Dense(count: 4_608, name: "t_embedding_mlp_out")
  let adalnProj = Dense(count: 512, name: "adaln_proj")
  let adaln = adalnProj(tMlpOut(tMlpIn(tEmbed).swish())).swish()

  var blockMappers = [ModelWeightMapper]()
  for i in 0..<34 {
    let (mapper, block) = Ideogram4BlockFixed(prefix: "layers.\(i)")
    outs.append(block(adaln))
    blockMappers.append(mapper)
  }
  let finalAdaln = Dense(count: 4_608, name: "final_ada_ln")
  outs.append(1 + finalAdaln(adaln.swish()))

  let mapper: ModelWeightMapper = { format in
    var mapping = ModelWeightMapping()
    for blockMapper in blockMappers {
      mapping.merge(blockMapper(format)) { v, _ in v }
    }
    mapping["embed_image_indicator.weight"] = [indicatorEmbedding.weight.name]
    if let referenceIndicatorEmbedding {
      mapping["reference_latent_indicator.weight"] = [referenceIndicatorEmbedding.weight.name]
    }
    if let referenceProj {
      mapping["ref_latent_proj.weight"] = [referenceProj.weight.name]
      mapping["ref_latent_proj.bias"] = [referenceProj.bias.name]
    }
    if hasTextConditioning {
      mapping["llm_cond_norm.weight"] = [llmNorm.weight.name]
      mapping["llm_cond_proj.weight"] = [llmProj.weight.name]
      mapping["llm_cond_proj.bias"] = [llmProj.bias.name]
    }
    mapping["t_embedding.mlp_in.weight"] = [tMlpIn.weight.name]
    mapping["t_embedding.mlp_in.bias"] = [tMlpIn.bias.name]
    mapping["t_embedding.mlp_out.weight"] = [tMlpOut.weight.name]
    mapping["t_embedding.mlp_out.bias"] = [tMlpOut.bias.name]
    mapping["adaln_proj.weight"] = [adalnProj.weight.name]
    mapping["adaln_proj.bias"] = [adalnProj.bias.name]
    mapping["final_layer.adaln_modulation.weight"] = [finalAdaln.weight.name]
    mapping["final_layer.adaln_modulation.bias"] = [finalAdaln.bias.name]
    return mapping
  }
  return (mapper, Model(inputs, outs))
}

public func Ideogram4(
  batchSize: Int, height: Int, width: Int, textLength: Int,
  usesFlashAttention: FlashAttentionLevel
) -> (ModelWeightMapper, Model) {
  precondition(height % 2 == 0 && width % 2 == 0 && textLength >= 0)
  let h = height / 2
  let w = width / 2
  let imageLength = h * w
  let tokenLength = textLength + imageLength
  let x = Input()
  let imageIndicator = Input()
  let rot = Input()
  let xImage = x.reshaped([batchSize, h, 2, w, 2, 32]).permuted(0, 1, 3, 2, 4, 5)
    .contiguous().reshaped([batchSize, imageLength, 128])
  let inputProj = Dense(count: 4_608, name: "input_proj")
  let imageOut = inputProj(xImage) + imageIndicator.reshaped([1, imageLength, 4_608])
  let textOut: Model.IO? = textLength > 0 ? Input() : nil
  var out =
    textOut.map { Functional.concat(axis: 1, imageOut, $0).to(.Float32) }
    ?? imageOut.to(.Float32)
  let rotResized = rot.reshaped(.NHWC(1, tokenLength, 1, 256))

  var blockMappers = [ModelWeightMapper]()
  var adalns = [Input]()
  let layers = 34
  for i in 0..<layers {
    let (mapper, block) = Ideogram4Block(
      prefix: "layers.\(i)", batchSize: batchSize, tokenLength: tokenLength,
      imageLength: imageLength,
      contextBlockPreOnly: i == layers - 1, usesFlashAttention: usesFlashAttention)
    let blockAdalns = (0..<4).map { _ in Input() }
    out = block([out, rotResized] + blockAdalns)
    adalns.append(contentsOf: blockAdalns)
    blockMappers.append(mapper)
  }

  let norm = LayerNorm(epsilon: 1e-6, axis: [2], elementwiseAffine: false)
  let finalScale = Input()
  let finalLinear = Dense(count: 128, name: "final_linear")
  out = -finalLinear(norm(out).to(.Float16) .* finalScale)
  out = out.reshaped([batchSize, h, w, 2, 2, 32]).permuted(0, 1, 3, 2, 4, 5).contiguous()
    .reshaped([
      batchSize, height, width, 32,
    ])

  let mapper: ModelWeightMapper = { format in
    var mapping = ModelWeightMapping()
    for blockMapper in blockMappers {
      mapping.merge(blockMapper(format)) { v, _ in v }
    }
    mapping["input_proj.weight"] = [inputProj.weight.name]
    mapping["input_proj.bias"] = [inputProj.bias.name]
    mapping["final_layer.linear.weight"] = [finalLinear.weight.name]
    mapping["final_layer.linear.bias"] = [finalLinear.bias.name]
    return mapping
  }
  return (
    mapper,
    Model(
      [x] + (textOut.map { [$0] } ?? []) + [imageIndicator, rot] + adalns + [finalScale], [out])
  )
}

private func LoRAIdeogram4Attention(
  prefix: String, batchSize: Int, tokenLength: Int, imageLength: Int, contextBlockPreOnly: Bool,
  usesFlashAttention: FlashAttentionLevel, layerIndex: Int,
  configuration: LoRANetworkConfiguration
) -> (ModelWeightMapper, Model) {
  precondition(!contextBlockPreOnly || imageLength <= tokenLength)
  let queryLength = contextBlockPreOnly ? imageLength : tokenLength
  let x = Input()
  let rot = Input()
  let q = LoRADense(
    count: 4_608, configuration: configuration, noBias: true, index: layerIndex, name: "q")
  let k = LoRADense(
    count: 4_608, configuration: configuration, noBias: true, index: layerIndex, name: "k")
  let v = LoRADense(
    count: 4_608, configuration: configuration, noBias: true, index: layerIndex, name: "v")
  let queryIn: Model.IO =
    contextBlockPreOnly
    ? x.reshaped([batchSize, queryLength, 4_608], strides: [tokenLength * 4_608, 4_608, 1])
      .contiguous() : x
  var queries = q(queryIn).reshaped([batchSize, queryLength, 18, 256])
  let normQ = RMSNorm(epsilon: 1e-5, axis: [3], name: "norm_q")
  queries = normQ(queries)
  var keys = k(x).reshaped([batchSize, tokenLength, 18, 256])
  let normK = RMSNorm(epsilon: 1e-5, axis: [3], name: "norm_k")
  keys = normK(keys)
  let values = v(x).reshaped([batchSize, tokenLength, 18, 256])
  keys = Functional.cmul(left: keys, right: rot)
  let queryRot: Model.IO =
    contextBlockPreOnly
    ? rot.reshaped(
      [1, queryLength, 1, 256],
      strides: [
        tokenLength * 256, 256, 256, 1,
      ]) : rot
  queries = Functional.cmul(left: queries, right: queryRot)
  var out: Model.IO
  switch usesFlashAttention {
  case .none:
    let transposedKeys = keys.permuted(0, 2, 1, 3)
    let transposedQueries = ((1.0 / Float(256).squareRoot()) * queries).permuted(0, 2, 1, 3)
    let transposedValues = values.permuted(0, 2, 1, 3)
    var dot = Matmul(transposeB: (2, 3))(transposedQueries, transposedKeys)
    dot = dot.reshaped([batchSize * 18 * queryLength, tokenLength])
    dot = dot.softmax()
    dot = dot.reshaped([batchSize, 18, queryLength, tokenLength])
    out = dot * transposedValues
    out = out.reshaped([batchSize, 18, queryLength, 256]).transposed(1, 2).reshaped([
      batchSize, queryLength, 4_608,
    ])
  case .scale1:
    let scaledDotProductAttention = ScaledDotProductAttention(scale: 1, flags: [.Float16])
    out = scaledDotProductAttention(
      (1.0 / Float(256).squareRoot()) * queries, keys, values
    ).reshaped([batchSize, queryLength, 4_608])
  case .scaleMerged, .quantized:
    let scaledDotProductAttention = ScaledDotProductAttention(
      scale: 1.0 / Float(256).squareRoot(), useHadamard: true,
      flags: usesFlashAttention == .quantized ? [.Int8] : [.Float16])
    out = scaledDotProductAttention(queries, keys, values).reshaped([
      batchSize, queryLength, 4_608,
    ])
  }
  let o = LoRADense(
    count: 4_608, configuration: configuration, noBias: true, index: layerIndex, name: "o")
  out = o(out)
  let mapper: ModelWeightMapper = { format in
    var mapping = ModelWeightMapping()
    switch format {
    case .generativeModels:
      mapping["\(prefix).attention.qkv.weight"] = ModelWeightElement(
        [q.weight.name, k.weight.name, v.weight.name], offsets: [0, 4_608, 9_216],
        interleavedIndices: [0, 1], numberOfHeads: 18, headDimension: 256)
      mapping["\(prefix).attention.o.weight"] = [o.weight.name]
    case .diffusers:
      mapping["\(prefix).attention.to_q.weight"] = ModelWeightElement(
        [q.weight.name], interleavedIndices: [0], numberOfHeads: 18, headDimension: 256)
      mapping["\(prefix).attention.to_k.weight"] = ModelWeightElement(
        [k.weight.name], interleavedIndices: [0], numberOfHeads: 18, headDimension: 256)
      mapping["\(prefix).attention.to_v.weight"] = [v.weight.name]
      mapping["\(prefix).attention.to_out.0.weight"] = [o.weight.name]
    }
    mapping["\(prefix).attention.norm_q.weight"] = ModelWeightElement(
      [normQ.weight.name], interleavedIndices: [0], numberOfHeads: 1, headDimension: 256)
    mapping["\(prefix).attention.norm_k.weight"] = ModelWeightElement(
      [normK.weight.name], interleavedIndices: [0], numberOfHeads: 1, headDimension: 256)
    return mapping
  }
  return (mapper, Model([x, rot], [out]))
}

private func LoRAIdeogram4MLP(
  prefix: String, layerIndex: Int, configuration: LoRANetworkConfiguration
) -> (ModelWeightMapper, Model) {
  let x = Input()
  let w1 = LoRADense(
    count: 12_288, configuration: configuration, noBias: true, index: layerIndex, name: "w1")
  let w3 = LoRADense(
    count: 12_288, configuration: configuration, noBias: true, index: layerIndex, name: "w3")
  let w2 = LoRADense(
    count: 4_608, configuration: configuration, noBias: true, index: layerIndex, name: "w2")
  let out = w2(Functional.swishMul(value: w3(x), gate: w1(x)))
  let mapper: ModelWeightMapper = { _ in
    var mapping = ModelWeightMapping()
    mapping["\(prefix).feed_forward.w1.weight"] = [w1.weight.name]
    mapping["\(prefix).feed_forward.w2.weight"] = [w2.weight.name]
    mapping["\(prefix).feed_forward.w3.weight"] = [w3.weight.name]
    return mapping
  }
  return (mapper, Model([x], [out]))
}

private func LoRAIdeogram4Block(
  prefix: String, batchSize: Int, tokenLength: Int, imageLength: Int, contextBlockPreOnly: Bool,
  usesFlashAttention: FlashAttentionLevel, layerIndex: Int,
  configuration: LoRANetworkConfiguration
) -> (ModelWeightMapper, Model) {
  let x = Input()
  let rot = Input()
  let scaleMSA = Input()
  let gateMSA = Input()
  let scaleMLP = Input()
  let gateMLP = Input()

  let attentionNorm1 = RMSNorm(epsilon: 1e-5, axis: [2], name: "attention_norm1")
  let attnIn = attentionNorm1(x).to(.Float16) .* scaleMSA
  let (attentionMapper, attention) = LoRAIdeogram4Attention(
    prefix: prefix, batchSize: batchSize, tokenLength: tokenLength, imageLength: imageLength,
    contextBlockPreOnly: contextBlockPreOnly, usesFlashAttention: usesFlashAttention,
    layerIndex: layerIndex, configuration: configuration)
  let attentionNorm2 = RMSNorm(epsilon: 1e-5, axis: [2], name: "attention_norm2")
  let xIn: Model.IO =
    contextBlockPreOnly
    ? x.reshaped([batchSize, imageLength, 4_608], strides: [tokenLength * 4_608, 4_608, 1])
      .contiguous() : x
  var out = xIn + (attentionNorm2(attention(attnIn, rot)) .* gateMSA).to(of: xIn)
  let ffnNorm1 = RMSNorm(epsilon: 1e-5, axis: [2], name: "ffn_norm1")
  let (mlpMapper, mlp) = LoRAIdeogram4MLP(
    prefix: prefix, layerIndex: layerIndex, configuration: configuration)
  let ffnNorm2 = RMSNorm(epsilon: 1e-5, axis: [2], name: "ffn_norm2")
  out = out + (ffnNorm2(mlp(ffnNorm1(out).to(.Float16) .* scaleMLP)) .* gateMLP).to(of: out)
  let mapper: ModelWeightMapper = { format in
    var mapping = ModelWeightMapping()
    mapping.merge(attentionMapper(format)) { v, _ in v }
    mapping.merge(mlpMapper(format)) { v, _ in v }
    mapping["\(prefix).attention_norm1.weight"] = [attentionNorm1.weight.name]
    mapping["\(prefix).attention_norm2.weight"] = [attentionNorm2.weight.name]
    mapping["\(prefix).ffn_norm1.weight"] = [ffnNorm1.weight.name]
    mapping["\(prefix).ffn_norm2.weight"] = [ffnNorm2.weight.name]
    return mapping
  }
  return (mapper, Model([x, rot, scaleMSA, gateMSA, scaleMLP, gateMLP], [out]))
}

private func LoRAIdeogram4BlockFixed(
  prefix: String, layerIndex: Int, configuration: LoRANetworkConfiguration
) -> (ModelWeightMapper, Model) {
  let adaln = Input()
  let adaLNs = (0..<4).map {
    LoRADense(count: 4_608, configuration: configuration, index: layerIndex, name: "ada_ln_\($0)")
  }
  let scaleMSA = 1 + adaLNs[0](adaln)
  let gateMSA = adaLNs[1](adaln).tanh()
  let scaleMLP = 1 + adaLNs[2](adaln)
  let gateMLP = adaLNs[3](adaln).tanh()
  let mapper: ModelWeightMapper = { _ in
    var mapping = ModelWeightMapping()
    mapping["\(prefix).adaln_modulation.weight"] = ModelWeightElement(
      adaLNs.map { $0.weight.name }, offsets: [0, 4_608, 9_216, 13_824])
    mapping["\(prefix).adaln_modulation.bias"] = ModelWeightElement(
      adaLNs.map { $0.bias.name }, offsets: [0, 4_608, 9_216, 13_824])
    return mapping
  }
  return (mapper, Model([adaln], [scaleMSA, gateMSA, scaleMLP, gateMLP]))
}

/// `Ideogram4Fixed` with LoRA layers, for text conditioning; takes the same inputs.
public func LoRAIdeogram4Fixed(
  timesteps: Int, hasReferenceConditioning: Bool = false, hasReferences: Bool = false,
  LoRAConfiguration: LoRANetworkConfiguration
) -> (ModelWeightMapper, Model) {
  precondition(timesteps > 0)
  precondition(!hasReferences || hasReferenceConditioning)
  let textFeatures = Input()
  let textIndicatorIDs = Input()
  let imageIndicatorIDs = Input()
  let tEmbed = Input()

  let indicatorEmbedding = Embedding(
    FloatType.self, vocabularySize: 2, embeddingSize: 4_608, name: "indicator_embedding")
  let referenceIndicatorEmbedding: Embedding? =
    hasReferenceConditioning
    ? Embedding(
      FloatType.self, vocabularySize: 2, embeddingSize: 4_608,
      name: "reference_indicator_embedding") : nil
  let llmNorm = RMSNorm(epsilon: 1e-6, axis: [2], name: "llm_cond_norm")
  let llmProj = LoRADense(
    count: 4_608, configuration: LoRAConfiguration, index: 0, name: "llm_cond_proj")
  var textIndicator = indicatorEmbedding(textIndicatorIDs)
  if let referenceIndicatorEmbedding {
    textIndicator = textIndicator + referenceIndicatorEmbedding(textIndicatorIDs)
  }
  var textOut = llmProj(llmNorm(textFeatures)) + textIndicator.reshaped([1, -1, 4_608])
  var imageIndicator = indicatorEmbedding(imageIndicatorIDs)
  var inputs: [Model.IO] = [textFeatures, textIndicatorIDs, imageIndicatorIDs]
  if let referenceIndicatorEmbedding {
    let imageReferenceIndicatorIDs = Input()
    imageIndicator = imageIndicator + referenceIndicatorEmbedding(imageReferenceIndicatorIDs)
    inputs.append(imageReferenceIndicatorIDs)
  }
  let referenceProj: Model? =
    hasReferences
    ? LoRADense(
      count: 4_608, configuration: LoRAConfiguration, index: 0, name: "ref_latent_proj") : nil
  if let referenceProj, let referenceIndicatorEmbedding {
    let referenceTokens = Input()
    let referenceIndicatorIDs = Input()
    let referenceImageIndicatorIDs = Input()
    let referenceIndicator =
      referenceIndicatorEmbedding(referenceIndicatorIDs)
      + indicatorEmbedding(referenceImageIndicatorIDs)
    let referenceOut = referenceProj(referenceTokens) + referenceIndicator.reshaped([1, -1, 4_608])
    textOut = Functional.concat(axis: 1, textOut, referenceOut)
    inputs += [referenceTokens, referenceIndicatorIDs, referenceImageIndicatorIDs]
  }
  inputs.append(tEmbed)

  let tMlpIn = LoRADense(
    count: 4_608, configuration: LoRAConfiguration, index: 0, name: "t_embedding_mlp_in")
  let tMlpOut = LoRADense(
    count: 4_608, configuration: LoRAConfiguration, index: 0, name: "t_embedding_mlp_out")
  let adalnProj = LoRADense(
    count: 512, configuration: LoRAConfiguration, index: 0, name: "adaln_proj")
  let adaln = adalnProj(tMlpOut(tMlpIn(tEmbed).swish())).swish()

  var blockMappers = [ModelWeightMapper]()
  var outs: [Model.IO] = [textOut, imageIndicator]
  for i in 0..<34 {
    let (mapper, block) = LoRAIdeogram4BlockFixed(
      prefix: "layers.\(i)", layerIndex: i, configuration: LoRAConfiguration)
    outs.append(block(adaln))
    blockMappers.append(mapper)
  }
  let finalAdaln = LoRADense(
    count: 4_608, configuration: LoRAConfiguration, index: 0, name: "final_ada_ln")
  outs.append(1 + finalAdaln(adaln.swish()))

  let mapper: ModelWeightMapper = { format in
    var mapping = ModelWeightMapping()
    for blockMapper in blockMappers {
      mapping.merge(blockMapper(format)) { v, _ in v }
    }
    mapping["embed_image_indicator.weight"] = [indicatorEmbedding.weight.name]
    if let referenceIndicatorEmbedding {
      mapping["reference_latent_indicator.weight"] = [referenceIndicatorEmbedding.weight.name]
    }
    if let referenceProj {
      mapping["ref_latent_proj.weight"] = [referenceProj.weight.name]
      mapping["ref_latent_proj.bias"] = [referenceProj.bias.name]
    }
    mapping["llm_cond_norm.weight"] = [llmNorm.weight.name]
    mapping["llm_cond_proj.weight"] = [llmProj.weight.name]
    mapping["llm_cond_proj.bias"] = [llmProj.bias.name]
    mapping["t_embedding.mlp_in.weight"] = [tMlpIn.weight.name]
    mapping["t_embedding.mlp_in.bias"] = [tMlpIn.bias.name]
    mapping["t_embedding.mlp_out.weight"] = [tMlpOut.weight.name]
    mapping["t_embedding.mlp_out.bias"] = [tMlpOut.bias.name]
    mapping["adaln_proj.weight"] = [adalnProj.weight.name]
    mapping["adaln_proj.bias"] = [adalnProj.bias.name]
    mapping["final_layer.adaln_modulation.weight"] = [finalAdaln.weight.name]
    mapping["final_layer.adaln_modulation.bias"] = [finalAdaln.bias.name]
    return mapping
  }
  return (mapper, Model(inputs, outs, trainable: false))
}

public func LoRAIdeogram4(
  batchSize: Int, height: Int, width: Int, textLength: Int,
  usesFlashAttention: FlashAttentionLevel, LoRAConfiguration: LoRANetworkConfiguration
) -> (ModelWeightMapper, Model) {
  precondition(height % 2 == 0 && width % 2 == 0)
  let h = height / 2
  let w = width / 2
  let imageLength = h * w
  let tokenLength = textLength + imageLength
  let x = Input()
  let textOut = Input()
  let imageIndicator = Input()
  let rot = Input()
  let xImage = x.reshaped([batchSize, h, 2, w, 2, 32]).permuted(0, 1, 3, 2, 4, 5)
    .contiguous().reshaped([batchSize, imageLength, 128])
  let inputProj = LoRADense(
    count: 4_608, configuration: LoRAConfiguration, index: 0, name: "input_proj")
  let imageOut = inputProj(xImage) + imageIndicator.reshaped([1, imageLength, 4_608])
  var out = Functional.concat(axis: 1, imageOut, textOut).to(.Float32)
  let rotResized = rot.reshaped(.NHWC(1, tokenLength, 1, 256))

  var blockMappers = [ModelWeightMapper]()
  var adalns = [Input]()
  let layers = 34
  for i in 0..<layers {
    let (mapper, block) = LoRAIdeogram4Block(
      prefix: "layers.\(i)", batchSize: batchSize, tokenLength: tokenLength,
      imageLength: imageLength,
      contextBlockPreOnly: i == layers - 1, usesFlashAttention: usesFlashAttention,
      layerIndex: i, configuration: LoRAConfiguration)
    let blockAdalns = (0..<4).map { _ in Input() }
    out = block([out, rotResized] + blockAdalns)
    adalns.append(contentsOf: blockAdalns)
    blockMappers.append(mapper)
  }

  let norm = LayerNorm(epsilon: 1e-6, axis: [2], elementwiseAffine: false)
  let finalScale = Input()
  let finalLinear = LoRADense(
    count: 128, configuration: LoRAConfiguration, index: 0, name: "final_linear")
  out = -finalLinear(norm(out).to(.Float16) .* finalScale)
  out = out.reshaped([batchSize, h, w, 2, 2, 32]).permuted(0, 1, 3, 2, 4, 5).contiguous()
    .reshaped([
      batchSize, height, width, 32,
    ])

  let mapper: ModelWeightMapper = { format in
    var mapping = ModelWeightMapping()
    for blockMapper in blockMappers {
      mapping.merge(blockMapper(format)) { v, _ in v }
    }
    mapping["input_proj.weight"] = [inputProj.weight.name]
    mapping["input_proj.bias"] = [inputProj.bias.name]
    mapping["final_layer.linear.weight"] = [finalLinear.weight.name]
    mapping["final_layer.linear.bias"] = [finalLinear.bias.name]
    return mapping
  }
  return (
    mapper,
    Model([x, textOut, imageIndicator, rot] + adalns + [finalScale], [out], trainable: false)
  )
}
