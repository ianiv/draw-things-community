import Foundation
import NNC

/// One LyCORIS LoKr adapter on one source layer of a LoRA file: ΔW = kron(W1, W2), where W1
/// (outer, m × n) and W2 (inner, p × q) are each either a full matrix or a low-rank product
/// A · B. `LoRAImporter` folds alpha / rank and the import scale into W1 (or its A), so the only
/// scale left at load is the LoRA weight.
///
/// LoKr is never merged at load: the deltas are full rank, so merging would turn every adapted
/// weight of a quantized model back into 16-bit. It runs as a branch beside the base layer instead
/// (`LoKr.branch`), which never forms ΔW. `LoRALoader.loKrDelta` forms it, for writing a model
/// with the LoKr merged into its weights.
public struct LoKrFactors: Equatable {
  public var file: Int
  public var outerRows: Int
  public var outerColumns: Int
  public var innerRows: Int
  public var innerColumns: Int
  public var outerRank: Int?
  public var innerRank: Int?
  public init(
    file: Int, outerRows: Int, outerColumns: Int, innerRows: Int, innerColumns: Int,
    outerRank: Int? = nil, innerRank: Int? = nil
  ) {
    self.file = file
    self.outerRows = outerRows
    self.outerColumns = outerColumns
    self.innerRows = innerRows
    self.innerColumns = innerColumns
    self.outerRank = outerRank
    self.innerRank = innerRank
  }
  public var inputCount: Int { outerColumns * innerColumns }
  public var outputCount: Int { outerRows * innerRows }
}

public enum LoKr {
  /// The source layers' products `LoRALoader.loKrDelta` formed for the layer asked for last.
  public final class ProductCache {
    var layer: String?
    var products = [String: Tensor<Float>]()

    public init() {}

    func keep(layer: String) {
      guard layer != self.layer else { return }
      self.layer = layer
      products = [:]
    }
  }

  /// A source layer can feed several engine weights (ComfyUI's fused MiniMax H3 `qkv_proj` feeds
  /// `q`, `k` and `v`), and a Kronecker product cannot be split along their boundaries, so the
  /// factors are stored per source layer and the engine weights it feeds are named in the key, in
  /// the source's row order: `__dit__[lokr~q+k+v~5]__w1__`.
  public static func key(modelPrefix: String, targets: [String], layer: Int, factor: String)
    -> String
  {
    return "__\(modelPrefix)__[lokr~\(groupKey(targets: targets, layer: layer))]__\(factor)__"
  }

  /// The key `LoRANetworkConfiguration.lokr` uses for one source layer.
  public static func groupKey(targets: [String], layer: Int) -> String {
    return "\(targets.joined(separator: "+"))~\(layer)"
  }

  public static func parseGroupKey(_ key: String) -> (targets: [String], layer: Int)? {
    let parts = key.components(separatedBy: "~")
    guard parts.count == 2, let layer = Int(parts[1]) else { return nil }
    return (parts[0].components(separatedBy: "+"), layer)
  }

  /// Factor shapes of every LoKr layer in `files`, keyed by `groupKey`. The file index is the
  /// file's position in `files`, which must be the order `LoRALoader.openStore` gets.
  public static func factors(
    _ graph: DynamicGraph, of files: [String], modelPrefix: String = "dit"
  ) -> [String: [LoKrFactors]] {
    var result = [String: [LoKrFactors]]()
    let head = "__\(modelPrefix)__[lokr~"
    for (index, file) in files.enumerated() {
      graph.openStore(file, flags: .readOnly) { store in
        var groups = Set<String>()
        for key in store.keys where key.hasPrefix(head) {
          guard let end = key.firstIndex(of: "]") else { continue }
          groups.insert(String(key[key.index(key.startIndex, offsetBy: head.count)..<end]))
        }
        for group in groups.sorted() {
          func shape(_ factor: String) -> TensorShape? {
            return store.read(like: "\(head)\(group)]__\(factor)__")?.shape
          }
          var factors = LoKrFactors(
            file: index, outerRows: 0, outerColumns: 0, innerRows: 0, innerColumns: 0)
          if let w1 = shape("w1"), w1.count == 2 {
            factors.outerRows = w1[0]
            factors.outerColumns = w1[1]
          } else if let a = shape("w1_a"), let b = shape("w1_b"), a.count == 2, b.count == 2,
            a[1] == b[0]
          {
            factors.outerRows = a[0]
            factors.outerColumns = b[1]
            factors.outerRank = a[1]
          } else {
            continue
          }
          if let w2 = shape("w2"), w2.count == 2 {
            factors.innerRows = w2[0]
            factors.innerColumns = w2[1]
          } else if let a = shape("w2_a"), let b = shape("w2_b"), a.count == 2, b.count == 2,
            a[1] == b[0]
          {
            factors.innerRows = a[0]
            factors.innerColumns = b[1]
            factors.innerRank = a[1]
          } else {
            continue
          }
          result[group, default: []].append(factors)
        }
      }
    }
    return result
  }

  /// The parameter name of one factor in the graph. It carries everything `LoRALoader` needs to
  /// find the tensor (file, source layer, factor), so it does not depend on occurrence numbering.
  static func parameterName(file: Int, group: String, factor: String) -> String {
    return "lokr~\(file)~\(group)~\(factor)"
  }

  /// Parses a reader name such as `__dit__[t-lokr~0~q+k+v~5~w1-0-0]` into the store key of the
  /// factor, the file index and the factor name.
  static func storeKey(forParameter name: String) -> (key: String, file: Int, factor: String)? {
    guard let open = name.range(of: "[t-lokr~"), name.hasPrefix("__") else { return nil }
    let modelPrefix = name[name.index(name.startIndex, offsetBy: 2)..<open.lowerBound]
    guard modelPrefix.hasSuffix("__") else { return nil }
    let rest = name[open.upperBound...]
    guard let dash = rest.firstIndex(of: "-") else { return nil }
    let parts = rest[..<dash].components(separatedBy: "~")
    guard parts.count == 4, let file = Int(parts[0]) else { return nil }
    let group = "\(parts[1])~\(parts[2])"
    return ("__\(modelPrefix.dropLast(2))__[lokr~\(group)]__\(parts[3])__", file, parts[3])
  }

  /// kron(W1, W2) · x for x of shape [1, tokens, n · q], without forming the product: with x
  /// viewed as X (tokens × n × q), the output viewed as (tokens × m × p) is W1 · X · W2ᵀ per token,
  /// whose row i · p + k is row (i, k) of the Kronecker product. Returns [1, tokens, m · p].
  ///
  /// W2 is applied as a dense layer over all tokens · n rows. W1 is small (LyCORIS factors of 4 to
  /// 16), so applying it as a dense layer too would be a matrix product with an inner size of n
  /// over tokens · p rows, between two transposes, which is many times slower; it is a batched
  /// product broadcast over the tokens instead, which needs no transpose.
  public static func branch(
    _ x: Model.IO, tokens: Int, factors: LoKrFactors, group: String
  ) -> Model.IO {
    let m = factors.outerRows
    let n = factors.outerColumns
    let p = factors.innerRows
    let q = factors.innerColumns
    func name(_ factor: String) -> String {
      return parameterName(file: factors.file, group: group, factor: factor)
    }
    var out = x.reshaped([tokens * n, q])
    if let rank = factors.innerRank {
      out = Dense(count: p, noBias: true, name: name("w2_a"))(
        Dense(count: rank, noBias: true, name: name("w2_b"))(out))
    } else {
      out = Dense(count: p, noBias: true, name: name("w2"))(out)
    }
    let w1: Model.IO
    if let rank = factors.outerRank {
      let a = Parameter<Float16>(.GPU(0), .HWC(1, m, rank), name: name("w1_a"))
      let b = Parameter<Float16>(.GPU(0), .HWC(1, rank, n), name: name("w1_b"))
      w1 = Matmul()(a, b)
    } else {
      w1 = Parameter<Float16>(.GPU(0), .HWC(1, m, n), name: name("w1")).io
    }
    return Matmul()(w1, out.reshaped([tokens, n, p])).reshaped([1, tokens, m * p])
  }

  /// Sums the LoKr deltas of one layer's inputs into the engine weights they feed. `targets` are
  /// the engine weights that read `x`, with their output counts; a source layer applies when every
  /// weight it names is among them and its shapes fit. Returns each target's delta, [1, tokens,
  /// count].
  ///
  /// A target of a fused source layer gets a strided view of the layer's output, meant to be added
  /// to the base layer's output: elementwise ops read it in place, while copying it out
  /// (`contiguous()`) costs several times the add on Metal. `reorder`, when given, maps a branch's
  /// output (and its row count) to the same rows in the engine's order for the targets it names,
  /// whose views are then taken from it; it runs once per branch whatever the number of targets.
  ///
  /// `inputIsMatrix`: `x` is [tokens, inputCount], which is viewed as [1, tokens, inputCount]
  /// once a branch applies. `branch` can't reshape it directly: ccv keeps a view's strides when it
  /// is reshaped to new dimensions of the same rank, which don't fit when `x` is itself a view
  /// (an attention output). The view is only made for a branch, as a view nothing reads fails
  /// the model's construction.
  public static func deltas(
    _ x: Model.IO, tokens: Int, inputCount: Int, layer: Int,
    targets: [(name: String, count: Int)], configuration: LoRANetworkConfiguration,
    reorder: (targets: Set<String>, apply: (Model.IO, Int) -> Model.IO)? = nil,
    inputIsMatrix: Bool = false
  ) -> [String: Model.IO] {
    guard !configuration.lokr.isEmpty else { return [:] }
    let counts = [String: Int](targets.map { ($0.name, $0.count) }) { v, _ in v }
    var result = [String: Model.IO]()
    var input: Model.IO? = nil
    for (group, list) in configuration.lokr.sorted(by: { $0.key < $1.key }) {
      guard let (names, groupLayer) = parseGroupKey(group), groupLayer == layer else { continue }
      let sizes = names.compactMap { counts[$0] }
      guard sizes.count == names.count else { continue }
      let rows = sizes.reduce(0, +)
      for factors in list {
        guard factors.inputCount == inputCount, factors.outputCount == rows else { continue }
        let branchInput = input ?? (inputIsMatrix ? x.reshaped([1, tokens, inputCount]) : x)
        input = branchInput
        let y = branch(branchInput, tokens: tokens, factors: factors, group: group)
        let reordered: Model.IO? = reorder.flatMap { reorder in
          names.contains(where: reorder.targets.contains) ? reorder.apply(y, rows) : nil
        }
        var offset = 0
        for (name, count) in zip(names, sizes) {
          let source = reorder?.targets.contains(name) == true ? reordered! : y
          let slice =
            names.count == 1
            ? source
            : source.reshaped(
              [1, tokens, count], offset: [0, 0, offset], strides: [tokens * rows, rows, 1])
          offset += count
          if let existing = result[name] {
            result[name] = existing + slice
          } else {
            result[name] = slice
          }
        }
      }
    }
    return result
  }
}

extension LoRALoader {
  /// Loads one LoKr factor (see `LoKr.parameterName`), scaled by its file's LoRA weight on the
  /// outer factor. Returns nil for any other name.
  public func loadLoKr<FloatType: TensorNumeric & BinaryFloatingPoint>(
    _ graph: DynamicGraph, name: String, shape: TensorShape, of: FloatType.Type = FloatType.self
  ) -> DynamicGraph.Store.ModelReaderResult? {
    guard let (key, file, factor) = LoKr.storeKey(forParameter: name) else { return nil }
    guard file < stores.count,
      let tensor = stores[file].1.read(key, kind: .CPU, codec: [.q6p, .q8p, .ezm7, .externalData])
    else {
      return .fail
    }
    // The outer factor is a parameter shaped [1, m, n] for the batched product.
    guard tensor.shape.reduce(1, *) == shape.reduce(1, *) else { return .fail }
    let weight = weights[file]
    let result: Tensor<FloatType>
    if weight != 1 && (factor == "w1" || factor == "w1_a") {
      result = graph.withNoGrad {
        Tensor<FloatType>(
          from: (weight * graph.variable(Tensor<Float>(from: tensor))).rawValue)
      }
    } else {
      result = Tensor<FloatType>(bfloat16SafeFrom: tensor)
    }
    return .final(result.reshaped(format: result.format, shape: shape))
  }
}

extension LoRALoader {
  /// The dense LoKr delta for the model weight `name` (`__<prefix>__[t-<target>-<layer>-0]`,
  /// `shape` [rows, columns]): the sum over every LoKr source layer of every file that feeds
  /// `target` at that layer of the file's weight times its rows of kron(W1, W2), in FP32, or nil
  /// when none does. It equals what `LoKr.deltas` adds to the weight's output at run time, so a
  /// model whose weight is `W + delta` runs as the base model with the LoKrs beside it.
  ///
  /// A fused source layer's rows are split among its targets in order (as `LoKr.deltas` does),
  /// so the row counts of the other weights it names are needed: `rows` gives them by their model
  /// key. A source layer whose factor shapes don't fit is skipped, as at run time. MiniMax H3's
  /// main-block q and k take the RoPE row order (`MiniMaxH3InterleavedRoPERowOrder`), which the
  /// runtime applies to their branch outputs; the token refiner's (`refiner_q`, `refiner_k`)
  /// have no rotary embedding and keep the source's order.
  ///
  /// `cache`, when given, keeps each source layer's kron(W1, W2) for the other weights it feeds, so
  /// a fused layer (q, k and v) is formed once: ask for the weights of one layer together, as the
  /// cache only keeps the layer asked for last.
  public func loKrDelta(
    _ graph: DynamicGraph, name: String, shape: TensorShape, rows: (String) -> Int?,
    cache: LoKr.ProductCache? = nil
  ) -> Tensor<Float>? {
    guard shape.count == 2, name.hasPrefix("__"), name.hasSuffix("]"),
      let open = name.range(of: "__[t-")
    else { return nil }
    let modelPrefix = String(name[name.index(name.startIndex, offsetBy: 2)..<open.lowerBound])
    let parts = name[open.upperBound..<name.index(before: name.endIndex)].components(
      separatedBy: "-")
    guard parts.count == 3, parts[2] == "0", let layer = Int(parts[1]) else { return nil }
    let target = parts[0]
    let head = "__\(modelPrefix)__[lokr~"
    let count = shape[0]
    let columns = shape[1]
    func modelKey(_ target: String) -> String {
      return "__\(modelPrefix)__[t-\(target)-\(layer)-0]"
    }
    cache?.keep(layer: "\(modelPrefix)-\(layer)")
    var sum: DynamicGraph.Tensor<Float>? = nil
    graph.withNoGrad {
      for (file, keys) in self.keys.enumerated() {
        var groups = Set<String>()
        for key in keys where key.hasPrefix(head) {
          guard let end = key.firstIndex(of: "]") else { continue }
          groups.insert(String(key[key.index(key.startIndex, offsetBy: head.count)..<end]))
        }
        let store = stores[file].1
        for group in groups.sorted() {
          guard let (targets, groupLayer) = LoKr.parseGroupKey(group), groupLayer == layer,
            let index = targets.firstIndex(of: target)
          else { continue }
          let sizes = targets.map { $0 == target ? count : rows(modelKey($0)) }
          guard sizes.allSatisfy({ $0 != nil }) else { continue }
          let offset = sizes[..<index].reduce(0) { $0 + $1! }
          let total = sizes.reduce(0) { $0 + $1! }
          func read(_ factor: String) -> DynamicGraph.Tensor<Float>? {
            guard
              let tensor = store.read(
                "\(head)\(group)]__\(factor)__", kind: .CPU,
                codec: [.q6p, .q8p, .ezm7, .externalData]),
              tensor.shape.count == 2
            else { return nil }
            return graph.variable(Tensor<Float>(from: tensor).toGPU(0))
          }
          func factor(_ name: String) -> DynamicGraph.Tensor<Float>? {
            if let full = read(name) { return full }
            guard let a = read(name + "_a"), let b = read(name + "_b"), a.shape[1] == b.shape[0]
            else { return nil }
            return a * b
          }
          let cacheKey = "\(file)|\(group)"
          let product: Tensor<Float>
          if let cached = cache?.products[cacheKey] {
            guard cached.shape[0] == total, cached.shape[1] == columns else { continue }
            product = cached
          } else {
            guard let w1 = factor("w1"), let w2 = factor("w2") else { continue }
            let (m, n) = (w1.shape[0], w1.shape[1])
            let (p, q) = (w2.shape[0], w2.shape[1])
            guard m * p == total, n * q == columns else { continue }
            // Row i · p + k, column j · q + l of the product is W1[i, j] · W2[k, l].
            product = (w1.reshaped(.NCHW(m, 1, n, 1)) .* w2.reshaped(.NCHW(1, p, 1, q)))
              .reshaped(.NC(total, columns)).rawValue.toCPU()
            if targets.count > 1 { cache?.products[cacheKey] = product }
          }
          let order: [Int]? =
            (target == "q" || target == "k") && count % 128 == 0
            ? MiniMaxH3InterleavedRoPERowOrder(rows: count) : nil
          var slice = Tensor<Float>(.CPU, .NC(count, columns))
          product.withUnsafeBytes { source in
            slice.withUnsafeMutableBytes { destination in
              let rowBytes = columns * MemoryLayout<Float>.size
              for row in 0..<count {
                memcpy(
                  destination.baseAddress! + row * rowBytes,
                  source.baseAddress! + (offset + (order?[row] ?? row)) * rowBytes, rowBytes)
              }
            }
          }
          let delta = graph.variable(slice.toGPU(0))
          let weighted = weights[file] * delta
          sum = sum.map { Functional.add(left: $0, right: weighted) } ?? weighted
        }
      }
    }
    return sum?.rawValue.toCPU()
  }
}
