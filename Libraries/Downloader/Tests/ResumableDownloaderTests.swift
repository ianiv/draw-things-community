import CryptoKit
import Foundation
import Network
import XCTest

@testable import Downloader

final class ResumableDownloaderTests: XCTestCase {
  private var temporaryDirectory: URL!

  override func setUpWithError() throws {
    try super.setUpWithError()
    temporaryDirectory = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
      "ResumableDownloaderTests-\(UUID().uuidString)")
    try FileManager.default.createDirectory(
      at: temporaryDirectory, withIntermediateDirectories: true, attributes: nil)
  }

  override func tearDownWithError() throws {
    try? FileManager.default.removeItem(at: temporaryDirectory)
    temporaryDirectory = nil
    try super.tearDownWithError()
  }

  func testSegmentedDownloadUsesMultipleConnections() throws {
    let payload = makePayload(size: 24 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0.003)
    defer {
      server.stop()
    }

    let destination = temporaryDirectory.appendingPathComponent("multi-connection.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)

    let completion = expectation(description: "download-complete")
    var reportedError: Error? = nil

    downloader.resume { _, _, isComplete, error in
      if let error {
        reportedError = error
        completion.fulfill()
        return
      }
      if isComplete {
        completion.fulfill()
      }
    }

    wait(for: [completion], timeout: 60)
    XCTAssertNil(reportedError)
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    XCTAssertGreaterThan(server.maxConcurrentRangeRequests, 1)
  }

  func testCancelResumeRevalidatesCompletedBlocks() throws {
    let payload = makePayload(size: 16 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0.005)
    defer {
      server.stop()
    }

    let destination = temporaryDirectory.appendingPathComponent("cancel-resume.bin")
    let partialURL = destination.appendingPathExtension("partial")
    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)

    let cancelled = expectation(description: "download-cancelled")
    cancelled.assertForOverFulfill = false

    let cancelLock = NSLock()
    var didCancel = false
    downloader.resume { totalBytesWritten, _, _, error in
      XCTAssertNil(error)
      cancelLock.lock()
      defer {
        cancelLock.unlock()
      }
      guard !didCancel, totalBytesWritten >= 4 * 1024 * 1024 else { return }
      didCancel = true
      downloader.cancel()
      cancelled.fulfill()
    }

    wait(for: [cancelled], timeout: 30)
    Thread.sleep(forTimeInterval: 0.5)

    XCTAssertTrue(FileManager.default.fileExists(atPath: partialURL.path))

    var partial = try Data(contentsOf: partialURL)
    partial.withUnsafeMutableBytes { rawBuffer in
      guard let baseAddress = rawBuffer.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
        return
      }
      baseAddress[0] ^= 0xff
    }
    try partial.write(to: partialURL, options: .atomic)

    let resumed = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    let completion = expectation(description: "resume-complete")
    var completionError: Error? = nil

    resumed.resume { _, _, isComplete, error in
      if let error {
        completionError = error
        completion.fulfill()
        return
      }
      if isComplete {
        completion.fulfill()
      }
    }

    wait(for: [completion], timeout: 60)
    XCTAssertNil(completionError)
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    XCTAssertGreaterThanOrEqual(server.rangeRequestCount(forStartOffset: 0), 2)
    XCTAssertLessThan(server.totalRangeBytesServed, Int64(payload.count * 2))
  }

  func testURLSessionDownloadTaskCancelBeforeTaskCreationDoesNotStartDownload() throws {
    let payload = makePayload(size: 8 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0.01)
    defer {
      server.stop()
    }

    let destination = temporaryDirectory.appendingPathComponent("download-task-cancel.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url,
      localUrl: destination,
      sha256: nil,
      backend: .downloadTask)
    downloader.resume { _, _, _, _ in }
    downloader.cancel()
    Thread.sleep(forTimeInterval: 0.5)

    XCTAssertFalse(FileManager.default.fileExists(atPath: destination.path))
  }

  func testResumeDataBytesReceivedParsesPropertyList() throws {
    let data = try PropertyListSerialization.data(
      fromPropertyList: ["NSURLSessionResumeBytesReceived": 2_097_152],
      format: .binary,
      options: 0)
    XCTAssertEqual(resumeDataBytesReceived(data), 2_097_152)
  }

  func testProbeReportsExpectedLengthAndRangeSupport() throws {
    let payload = makePayload(size: 4 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0)
    defer {
      server.stop()
    }

    let probed = expectation(description: "download-probed")
    var probeResult: Result<URLDownloadProbe, Error>? = nil

    ResumableDownloader.probe(remoteUrl: server.url) { result in
      probeResult = result
      probed.fulfill()
    }

    wait(for: [probed], timeout: 30)
    let probe = try XCTUnwrap(probeResult?.get())
    XCTAssertEqual(probe.expectedLength, Int64(payload.count))
    XCTAssertTrue(probe.supportsSegmentedDownloads)
  }

  func testSegmentedResumeReportsRestoredProgressImmediately() throws {
    let payload = makePayload(size: 16 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0.005)
    defer {
      server.stop()
    }

    let destination = temporaryDirectory.appendingPathComponent("segmented-progress.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url,
      localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)

    let cancelled = expectation(description: "segmented-cancelled")
    cancelled.assertForOverFulfill = false

    var cancelledBytes: Int64 = 0
    let cancelLock = NSLock()
    var didCancel = false
    downloader.resume { totalBytesWritten, _, _, error in
      XCTAssertNil(error)
      cancelLock.lock()
      defer {
        cancelLock.unlock()
      }
      guard !didCancel, totalBytesWritten >= 10 * 1024 * 1024 else { return }
      didCancel = true
      cancelledBytes = totalBytesWritten
      downloader.cancel()
      cancelled.fulfill()
    }

    wait(for: [cancelled], timeout: 30)
    Thread.sleep(forTimeInterval: 0.5)

    let resumed = ResumableDownloader(
      remoteUrl: server.url,
      localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    let restoredProgress = expectation(description: "segmented-restored-progress")
    restoredProgress.assertForOverFulfill = false

    var firstResumedProgress: Int64? = nil
    resumed.resume { totalBytesWritten, totalBytesExpectedToWrite, _, error in
      XCTAssertNil(error)
      guard firstResumedProgress == nil else { return }
      firstResumedProgress = totalBytesWritten
      XCTAssertEqual(totalBytesExpectedToWrite, Int64(payload.count))
      resumed.cancel()
      restoredProgress.fulfill()
    }

    wait(for: [restoredProgress], timeout: 30)
    XCTAssertNotNil(firstResumedProgress)
    XCTAssertGreaterThan(firstResumedProgress ?? 0, 0)
    XCTAssertLessThanOrEqual(firstResumedProgress ?? 0, cancelledBytes)
  }

  func testSegmentedDownloadReportsInFlightByteProgress() throws {
    let payload = makePayload(size: 8 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0.003)
    defer {
      server.stop()
    }

    let destination = temporaryDirectory.appendingPathComponent("segmented-inflight-progress.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url,
      localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)

    let completion = expectation(description: "segmented-inflight-progress-complete")
    let progressLock = NSLock()
    var progressValues: [Int64] = []
    var reportedError: Error? = nil

    downloader.resume { totalBytesWritten, totalBytesExpectedToWrite, isComplete, error in
      XCTAssertEqual(totalBytesExpectedToWrite, Int64(payload.count))
      if let error {
        reportedError = error
        completion.fulfill()
        return
      }
      progressLock.lock()
      progressValues.append(totalBytesWritten)
      progressLock.unlock()
      if isComplete {
        completion.fulfill()
      }
    }

    wait(for: [completion], timeout: 60)
    XCTAssertNil(reportedError)
    XCTAssertEqual(try Data(contentsOf: destination), payload)

    progressLock.lock()
    let sawSubBlockProgress = progressValues.contains {
      $0 > 0 && $0 < Int64(payload.count) && $0 % Int64(1024 * 1024) != 0
    }
    progressLock.unlock()
    XCTAssertTrue(sawSubBlockProgress)
  }

  func testSegmentedDownloadRetriesTransientRangeFailure() throws {
    let payload = makePayload(size: 12 * 1024 * 1024)
    let server = try LocalRangeServer(
      payload: payload, chunkDelay: 0.003, transientRangeFailuresToInject: 1)
    defer {
      server.stop()
    }

    let destination = temporaryDirectory.appendingPathComponent("segmented-transient-retry.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url,
      localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)

    let completion = expectation(description: "segmented-transient-retry-complete")
    var reportedError: Error? = nil

    downloader.resume { _, _, isComplete, error in
      if let error {
        reportedError = error
        completion.fulfill()
        return
      }
      if isComplete {
        completion.fulfill()
      }
    }

    wait(for: [completion], timeout: 60)
    XCTAssertNil(reportedError)
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    let failedOffsets = server.transientFailureStartOffsets()
    XCTAssertEqual(failedOffsets.count, 1)
    XCTAssertGreaterThanOrEqual(server.rangeRequestCount(forStartOffset: failedOffsets[0]), 2)
  }

  func testSegmentedDownloadRetriesIncompleteRangeBody() throws {
    let payload = makePayload(size: 12 * 1024 * 1024)
    let server = try LocalRangeServer(
      payload: payload, chunkDelay: 0.003, shortRangeResponsesToInject: 1)
    defer {
      server.stop()
    }

    let destination = temporaryDirectory.appendingPathComponent("segmented-short-body-retry.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url,
      localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)

    let completion = expectation(description: "segmented-short-body-retry-complete")
    var reportedError: Error? = nil

    downloader.resume { _, _, isComplete, error in
      if let error {
        reportedError = error
        completion.fulfill()
        return
      }
      if isComplete {
        completion.fulfill()
      }
    }

    wait(for: [completion], timeout: 60)
    XCTAssertNil(reportedError)
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    let shortBodyOffsets = server.shortResponseStartOffsets()
    XCTAssertEqual(shortBodyOffsets.count, 1)
    XCTAssertGreaterThanOrEqual(server.rangeRequestCount(forStartOffset: shortBodyOffsets[0]), 2)
  }

  func testSegmentedDownloadRetriesTransientHTTPRangeStatus() throws {
    let payload = makePayload(size: 12 * 1024 * 1024)
    let server = try LocalRangeServer(
      payload: payload, chunkDelay: 0.003, retryableStatusResponsesToInject: 1)
    defer {
      server.stop()
    }

    let destination = temporaryDirectory.appendingPathComponent("segmented-http-status-retry.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url,
      localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)

    let completion = expectation(description: "segmented-http-status-retry-complete")
    var reportedError: Error? = nil

    downloader.resume { _, _, isComplete, error in
      if let error {
        reportedError = error
        completion.fulfill()
        return
      }
      if isComplete {
        completion.fulfill()
      }
    }

    wait(for: [completion], timeout: 60)
    XCTAssertNil(reportedError)
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    let retryableStatusOffsets = server.retryableStatusStartOffsets()
    XCTAssertEqual(retryableStatusOffsets.count, 1)
    XCTAssertGreaterThanOrEqual(
      server.rangeRequestCount(forStartOffset: retryableStatusOffsets[0]), 2)
  }

  func testHeadersAreSentWithEveryRequest() throws {
    for backend in [ResumableDownloader.Backend.automatic, .downloadTask] {
      let payload = makePayload(size: 3 * 1024 * 1024)
      let server = try LocalRangeServer(payload: payload, chunkDelay: 0)
      defer {
        server.stop()
      }
      let destination = temporaryDirectory.appendingPathComponent("headers-\(backend).bin")
      let downloader = ResumableDownloader(
        remoteUrl: server.url, localUrl: destination,
        sha256: Data(SHA256.hash(data: payload)).hexString, backend: backend,
        headers: ["Authorization": "Bearer test-token", "X-Test": "1"])
      XCTAssertNil(try download(downloader))
      XCTAssertEqual(try Data(contentsOf: destination), payload)
      let requests = server.recordedRequests()
      XCTAssertGreaterThan(requests.count, 1)
      for request in requests {
        XCTAssertEqual(request.headers["authorization"], "Bearer test-token", request.method)
        XCTAssertEqual(request.headers["x-test"], "1", request.method)
      }
    }
  }

  func testAuthorizationIsDroppedOnRedirectToAnotherHost() throws {
    for backend in [ResumableDownloader.Backend.automatic, .downloadTask] {
      let payload = makePayload(size: 3 * 1024 * 1024)
      // The same machine under another host name, as a CDN would be.
      let cdn = try LocalRangeServer(payload: payload, chunkDelay: 0, host: "localhost")
      let origin = try LocalRangeServer(payload: Data([0]), chunkDelay: 0, redirectTo: cdn.url)
      defer {
        cdn.stop()
        origin.stop()
      }
      let destination = temporaryDirectory.appendingPathComponent("redirect-\(backend).bin")
      let downloader = ResumableDownloader(
        remoteUrl: origin.url, localUrl: destination,
        sha256: Data(SHA256.hash(data: payload)).hexString, backend: backend,
        headers: ["Authorization": "Bearer test-token", "X-Test": "1"])
      XCTAssertNil(try download(downloader))
      XCTAssertEqual(try Data(contentsOf: destination), payload)
      let originRequests = origin.recordedRequests()
      XCTAssertFalse(originRequests.isEmpty)
      for request in originRequests {
        XCTAssertEqual(request.headers["authorization"], "Bearer test-token")
      }
      let cdnRequests = cdn.recordedRequests()
      XCTAssertFalse(cdnRequests.isEmpty)
      for request in cdnRequests {
        XCTAssertNil(request.headers["authorization"], request.method)
        XCTAssertEqual(request.headers["x-test"], "1", request.method)
      }
    }
  }

  func testRedirectPolicyKeepsAuthorizationOnlyOnTheSameHost() throws {
    func redirect(from: String, to: String) -> URLRequest {
      var request = URLRequest(url: URL(string: to)!)
      request.setValue("Bearer test-token", forHTTPHeaderField: "Authorization")
      request.setValue("1", forHTTPHeaderField: "X-Test")
      request.setValue("session=1", forHTTPHeaderField: "Cookie")
      request.setValue("Basic x", forHTTPHeaderField: "Proxy-Authorization")
      let response = HTTPURLResponse(
        url: URL(string: from)!, statusCode: 302, httpVersion: nil, headerFields: nil)!
      return RedirectHeaderPolicy.redirectedRequest(request, from: response)
    }
    let sameHost = redirect(from: "https://huggingface.co/a", to: "https://huggingface.co/b")
    XCTAssertEqual(sameHost.value(forHTTPHeaderField: "Authorization"), "Bearer test-token")
    let cdn = redirect(from: "https://huggingface.co/a", to: "https://cdn-lfs.hf.co/b")
    XCTAssertNil(cdn.value(forHTTPHeaderField: "Authorization"))
    XCTAssertNil(cdn.value(forHTTPHeaderField: "Cookie"))
    XCTAssertNil(cdn.value(forHTTPHeaderField: "Proxy-Authorization"))
    XCTAssertEqual(cdn.value(forHTTPHeaderField: "X-Test"), "1")
    XCTAssertEqual(sameHost.value(forHTTPHeaderField: "Cookie"), "session=1")
    let insecure = redirect(from: "https://huggingface.co/a", to: "http://huggingface.co/b")
    XCTAssertNil(insecure.value(forHTTPHeaderField: "Authorization"))
  }

  func testDownloadTaskErrorPageIsNotSavedAsTheFile() throws {
    let server = try LocalRangeServer(payload: Data([0]), chunkDelay: 0, status: 403)
    defer {
      server.stop()
    }
    let destination = temporaryDirectory.appendingPathComponent("unauthorized.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination, sha256: nil, backend: .downloadTask)
    let error = try download(downloader)
    guard case .server(403)? = error as? ResumableDownloader.DownloadError else {
      return XCTFail("expected a 403 error, got \(String(describing: error))")
    }
    XCTAssertFalse(FileManager.default.fileExists(atPath: destination.path))
  }

  /// A Hub-like pair: `origin` redirects every request to `cdn` with a fresh `sig=N` query, and
  /// `cdn` (another host name for this machine) serves the payload.
  private func makeRedirectingServers(payload: Data, chunkDelay: TimeInterval = 0) throws -> (
    origin: LocalRangeServer, cdn: LocalRangeServer
  ) {
    let cdn = try LocalRangeServer(payload: payload, chunkDelay: chunkDelay, host: "localhost")
    let origin = try LocalRangeServer(payload: Data([0]), chunkDelay: 0, redirectTo: cdn.url)
    origin.redirectQuery = { number, _ in "sig=\(number)" }
    return (origin, cdn)
  }

  func testRangesGoStraightToTheRedirectTarget() throws {
    let payload = makePayload(size: 6 * 1024 * 1024)
    let (origin, cdn) = try makeRedirectingServers(payload: payload)
    defer {
      cdn.stop()
      origin.stop()
    }
    let destination = temporaryDirectory.appendingPathComponent("resolved-once.bin")
    let downloader = ResumableDownloader(
      remoteUrl: origin.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString,
      headers: ["Authorization": "Bearer test-token", "X-Test": "1"])
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)

    // The origin answers the probe and nothing else.
    let originRequests = origin.recordedRequests()
    XCTAssertEqual(originRequests.map(\.method), ["HEAD"])
    XCTAssertEqual(originRequests.first?.headers["authorization"], "Bearer test-token")
    // Every range goes to the CDN, at the URL the probe was redirected to, with no token.
    let cdnGets = cdn.recordedRequests().filter { $0.method == "GET" }
    XCTAssertEqual(cdnGets.count, 6)
    for request in cdn.recordedRequests() {
      XCTAssertNil(request.headers["authorization"], request.method)
      XCTAssertEqual(request.headers["x-test"], "1", request.method)
      XCTAssertTrue(request.target.hasSuffix("?sig=1"), request.target)
    }
    XCTAssertFalse(
      FileManager.default.fileExists(atPath: destination.appendingPathExtension("partial.map").path)
    )
  }

  func testRefusedRangeIsRetriedAfterResolvingAgain() throws {
    let payload = makePayload(size: 6 * 1024 * 1024)
    let (origin, cdn) = try makeRedirectingServers(payload: payload)
    defer {
      cdn.stop()
      origin.stop()
    }
    cdn.rangeRequestsBeforeInjection = 2
    cdn.rangeStatusesToInject = [(403, [])]
    let destination = temporaryDirectory.appendingPathComponent("re-resolved.bin")
    let downloader = ResumableDownloader(
      remoteUrl: origin.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString,
      headers: ["Authorization": "Bearer test-token"])
    let statistics = SegmentedDownloadStatistics()
    downloader.statistics = statistics
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)

    XCTAssertEqual(origin.recordedRequests().map(\.method), ["HEAD", "HEAD"])
    XCTAssertEqual(statistics.counts.resolves, 1)
    let cdnRequests = cdn.recordedRequests()
    XCTAssertTrue(cdnRequests.contains { $0.method == "GET" && $0.target.hasSuffix("?sig=2") })
    XCTAssertTrue(cdnRequests.allSatisfy { $0.headers["authorization"] == nil })
  }

  func testRangeRefusedAfterResolvingAgainFails() throws {
    let payload = makePayload(size: 6 * 1024 * 1024)
    let (origin, cdn) = try makeRedirectingServers(payload: payload)
    defer {
      cdn.stop()
      origin.stop()
    }
    cdn.rangeStatusesToInject = Array(repeating: (403, []), count: 1000)
    let destination = temporaryDirectory.appendingPathComponent("refused.bin")
    let downloader = ResumableDownloader(
      remoteUrl: origin.url, localUrl: destination, sha256: nil)
    let error = try download(downloader)
    guard case .server(403)? = error as? ResumableDownloader.DownloadError else {
      return XCTFail("expected a 403 error, got \(String(describing: error))")
    }
    // The probe, the re-resolve, then ranges sent to the origin to follow their own redirects.
    let originMethods = origin.recordedRequests().map(\.method)
    XCTAssertEqual(Array(originMethods.prefix(2)), ["HEAD", "HEAD"])
    XCTAssertTrue(originMethods.dropFirst(2).allSatisfy { $0 == "GET" })
    XCTAssertGreaterThan(originMethods.count, 2)
    XCTAssertFalse(FileManager.default.fileExists(atPath: destination.path))
  }

  func testFileChangedWhenResolvingAgainFails() throws {
    let payload = makePayload(size: 6 * 1024 * 1024)
    let (origin, cdn) = try makeRedirectingServers(payload: payload)
    defer {
      cdn.stop()
      origin.stop()
    }
    cdn.rangeRequestsBeforeInjection = 1
    cdn.rangeStatusesToInject = [(403, [])]
    cdn.changesETagAfterInjectedStatus = true
    let destination = temporaryDirectory.appendingPathComponent("changed.bin")
    let downloader = ResumableDownloader(
      remoteUrl: origin.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    let error = try download(downloader)
    guard case .unexpected? = error as? ResumableDownloader.DownloadError else {
      return XCTFail("expected .unexpected, got \(String(describing: error))")
    }
    XCTAssertEqual(origin.recordedRequests().map(\.method), ["HEAD", "HEAD"])
    XCTAssertFalse(FileManager.default.fileExists(atPath: destination.path))
  }

  func testRedirectRateLimitDelaysTheNextResolve() throws {
    let payload = makePayload(size: 6 * 1024 * 1024)
    let (origin, cdn) = try makeRedirectingServers(payload: payload)
    defer {
      cdn.stop()
      origin.stop()
    }
    origin.redirectHeaders = ["RateLimit: \"resolvers\";r=0;t=1"]
    cdn.rangeStatusesToInject = [(403, [])]
    let destination = temporaryDirectory.appendingPathComponent("resolver-limit.bin")
    let downloader = ResumableDownloader(
      remoteUrl: origin.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    let started = Date()
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    XCTAssertEqual(origin.recordedRequests().count, 2)
    XCTAssertGreaterThanOrEqual(Date().timeIntervalSince(started), 0.9)
  }

  func testRetryAfterPausesEveryLane() throws {
    let payload = makePayload(size: 24 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0.003)
    defer {
      server.stop()
    }
    server.rangeRequestsBeforeInjection = 8
    server.rangeStatusesToInject = [(429, ["Retry-After: 1"])]
    let destination = temporaryDirectory.appendingPathComponent("retry-after.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)

    let throttled = try XCTUnwrap(server.injectedStatusTimes().first)
    let requestTimes = server.rangeRequestTimes().map { $0.timeIntervalSince(throttled) }
    // Requests already on their way when the 429 went out may land just after it; after that
    // no lane asks for anything until Retry-After has passed.
    XCTAssertEqual(requestTimes.filter { $0 > 0.4 && $0 < 0.9 }, [])
    // …and they start again once it has, not after the 2 s default backoff.
    XCTAssertFalse(requestTimes.filter { $0 >= 0.9 && $0 < 1.8 }.isEmpty)
  }

  /// The time from each injected status to the next range request the server saw.
  private func pausesAfterInjectedStatuses(_ server: LocalRangeServer) -> [TimeInterval] {
    let requests = server.rangeRequestTimes()
    return server.injectedStatusTimes().map { injected in
      requests.filter { $0 > injected }.min()?.timeIntervalSince(injected) ?? .infinity
    }
  }

  func testZeroRetryAfterStillPausesAndEscalates() throws {
    let payload = makePayload(size: 8 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0)
    defer {
      server.stop()
    }
    server.rangeRequestsBeforeInjection = 1
    server.rangeStatusesToInject = [(429, ["Retry-After: 0"]), (503, ["Retry-After: 0"])]
    let destination = temporaryDirectory.appendingPathComponent("retry-after-zero.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    // One lane, so every request comes after the previous answer.
    downloader.tuning.maximumLanes = 1
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    let pauses = pausesAfterInjectedStatuses(server)
    XCTAssertEqual(pauses.count, 2)
    // `Retry-After: 0` still waits a second, and a second refusal in a row waits longer.
    XCTAssertGreaterThanOrEqual(pauses[0], 0.95)
    XCTAssertGreaterThanOrEqual(pauses[1], 1.9)
  }

  func testThrottlingBacksOffExponentiallyAndResets() throws {
    let payload = makePayload(size: 8 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0)
    defer {
      server.stop()
    }
    server.rangeRequestsBeforeInjection = 1
    server.rangeStatusesToInject = [(429, []), (429, []), (0, []), (429, [])]
    let destination = temporaryDirectory.appendingPathComponent("backoff.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    downloader.tuning.maximumLanes = 1
    downloader.tuning.initialBackoff = 0.5
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    let pauses = pausesAfterInjectedStatuses(server)
    XCTAssertEqual(pauses.count, 3)
    XCTAssertGreaterThanOrEqual(pauses[0], 0.45)
    // Doubled for the second refusal in a row…
    XCTAssertGreaterThanOrEqual(pauses[1], 0.95)
    // …and back to the start after a 206 (not doubled again to 2 s).
    XCTAssertGreaterThanOrEqual(pauses[2], 0.45)
    XCTAssertLessThan(pauses[2], 1.5)
  }

  func testHeadOnlyRedirectTargetFallsBackToFollowingRedirects() throws {
    let payload = makePayload(size: 6 * 1024 * 1024)
    let (origin, cdn) = try makeRedirectingServers(payload: payload)
    defer {
      cdn.stop()
      origin.stop()
    }
    // Targets are signed per method, and the CDN refuses a GET on one signed for HEAD.
    origin.redirectQuery = { number, method in "sig=\(method)-\(number)" }
    cdn.refusesRangeTargetsContaining = "sig=HEAD"
    let destination = temporaryDirectory.appendingPathComponent("head-only.bin")
    let downloader = ResumableDownloader(
      remoteUrl: origin.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString,
      headers: ["Authorization": "Bearer test-token"])
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)

    let originRequests = origin.recordedRequests()
    XCTAssertEqual(Array(originRequests.map(\.method).prefix(2)), ["HEAD", "HEAD"])
    XCTAssertEqual(originRequests.filter { $0.method == "GET" }.count, 6)
    XCTAssertTrue(originRequests.allSatisfy { $0.headers["authorization"] == "Bearer test-token" })
    XCTAssertTrue(cdn.recordedRequests().allSatisfy { $0.headers["authorization"] == nil })
  }

  func testRefreshAheadOfExpiry() throws {
    let payload = makePayload(size: 48 * 1024 * 1024)
    let (origin, cdn) = try makeRedirectingServers(payload: payload, chunkDelay: 0.03)
    defer {
      cdn.stop()
      origin.stop()
    }
    origin.redirectQuery = { number, _ in
      "sig=\(number)&Expires=\(Int(Date().timeIntervalSince1970) + 3)"
    }
    let destination = temporaryDirectory.appendingPathComponent("refresh.bin")
    let downloader = ResumableDownloader(
      remoteUrl: origin.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    downloader.tuning.minimumRefreshLifetime = 1
    downloader.tuning.refreshLeadTime = 1.5
    let statistics = SegmentedDownloadStatistics()
    downloader.statistics = statistics
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)

    XCTAssertGreaterThanOrEqual(statistics.counts.resolves, 1)
    XCTAssertTrue(origin.recordedRequests().allSatisfy { $0.method == "HEAD" })
    XCTAssertTrue(
      cdn.recordedRequests().contains { $0.method == "GET" && $0.target.contains("sig=2&") })
  }

  func testFailedRefreshKeepsDownloading() throws {
    let payload = makePayload(size: 48 * 1024 * 1024)
    let (origin, cdn) = try makeRedirectingServers(payload: payload, chunkDelay: 0.03)
    defer {
      cdn.stop()
      origin.stop()
    }
    origin.redirectQuery = { number, _ in
      "sig=\(number)&Expires=\(Int(Date().timeIntervalSince1970) + 3)"
    }
    // Every resolve after the probe is refused; the URL it gave keeps working.
    origin.statusAfterFirstRequest = 403
    let destination = temporaryDirectory.appendingPathComponent("refresh-refused.bin")
    let downloader = ResumableDownloader(
      remoteUrl: origin.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    downloader.tuning.minimumRefreshLifetime = 1
    downloader.tuning.refreshLeadTime = 1.5
    downloader.tuning.initialBackoff = 0.3
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    XCTAssertGreaterThanOrEqual(origin.recordedRequests().count, 2)
    XCTAssertTrue(
      cdn.recordedRequests().filter { $0.method == "GET" }.allSatisfy {
        $0.target.contains("sig=1&")
      })
  }

  func testLanesUseSeparateSessions() throws {
    let payload = makePayload(size: 24 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0.003)
    defer {
      server.stop()
    }
    let destination = temporaryDirectory.appendingPathComponent("lanes.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    let statistics = SegmentedDownloadStatistics()
    downloader.statistics = statistics
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)

    let counts = statistics.counts
    XCTAssertEqual(counts.sessionsCreated, 8)
    XCTAssertEqual(counts.lanesUsed, Set(0..<8))
    // One session per lane, each used by its lane only. (Sessions number their tasks from the
    // start, so lanes' tasks may share identifiers; `taskIdentifierCollisions` counts that.)
    XCTAssertEqual(counts.sessionLanes.count, 8)
    XCTAssertTrue(counts.sessionLanes.values.allSatisfy { $0.count == 1 })
    XCTAssertEqual(counts.sessionLanes.values.reduce(Set<Int>()) { $0.union($1) }, Set(0..<8))
    XCTAssertGreaterThan(server.maxConcurrentRangeRequests, 1)
  }

  func testSlowLaneIsRecycled() throws {
    let payload = makePayload(size: 48 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0.01)
    defer {
      server.stop()
    }
    server.slowRangeRequestsToInject = 1
    server.slowChunkDelay = 0.5
    let destination = temporaryDirectory.appendingPathComponent("slow-lane.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    downloader.tuning.watchdogInterval = 0.2
    downloader.tuning.slowBlockMinimumAge = 0.4
    downloader.tuning.laneRecycleInterval = 10
    let statistics = SegmentedDownloadStatistics()
    downloader.statistics = statistics
    let started = Date()
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)

    // The slowed block would take 8 s at its pace; it finished on a fresh session instead.
    XCTAssertLessThan(Date().timeIntervalSince(started), 6)
    XCTAssertGreaterThanOrEqual(statistics.counts.laneRecycles, 1)
    XCTAssertGreaterThan(statistics.counts.sessionsCreated, 8)
    let slowed = try XCTUnwrap(server.slowedStartOffsets().first)
    XCTAssertGreaterThanOrEqual(server.rangeRequestCount(forStartOffset: slowed), 2)
  }

  func testEvenlySlowLanesAreNotRecycled() throws {
    let payload = makePayload(size: 16 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0.05)
    defer {
      server.stop()
    }
    let destination = temporaryDirectory.appendingPathComponent("slow-link.bin")
    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    // Each window spans about 10 of the server's chunks, so scheduling jitter can't make one
    // lane look a quarter as fast as the rest.
    downloader.tuning.watchdogInterval = 0.5
    downloader.tuning.slowBlockMinimumAge = 0.6
    let statistics = SegmentedDownloadStatistics()
    downloader.statistics = statistics
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    XCTAssertEqual(statistics.counts.laneRecycles, 0)
    XCTAssertEqual(statistics.counts.sessionsCreated, 8)
  }

  func testExistingManifestKeepsItsBlockSize() throws {
    let payload = makePayload(size: 6 * 1024 * 1024)
    let server = try LocalRangeServer(payload: payload, chunkDelay: 0)
    defer {
      server.stop()
    }
    let destination = temporaryDirectory.appendingPathComponent("old-manifest.bin")
    let oldBlockSize = 2 * 1024 * 1024
    XCTAssertNotEqual(
      SegmentedResumableDownloaderBackend.defaultBlockSize(for: Int64(payload.count)),
      Int64(oldBlockSize))
    // A download left by an older build: first block done, its own block size.
    var partial = Data(count: payload.count)
    partial.replaceSubrange(0..<oldBlockSize, with: payload.prefix(oldBlockSize))
    try partial.write(to: destination.appendingPathExtension("partial"))
    let manifest = SegmentedDownloadManifest(
      version: SegmentedDownloadManifest.currentVersion,
      remoteURL: server.url.absoluteString,
      expectedLength: Int64(payload.count),
      blockSize: oldBlockSize,
      etag: "\"resumable-downloader-test\"",
      lastModified: "Sun, 29 Mar 2026 00:00:00 GMT",
      completedBlocks: [true, false, false],
      blockDigests: [Data(SHA256.hash(data: payload.prefix(oldBlockSize))), nil, nil])
    let encoder = PropertyListEncoder()
    encoder.outputFormat = .binary
    try encoder.encode(manifest).write(to: destination.appendingPathExtension("partial.map"))

    let downloader = ResumableDownloader(
      remoteUrl: server.url, localUrl: destination,
      sha256: Data(SHA256.hash(data: payload)).hexString)
    XCTAssertNil(try download(downloader))
    XCTAssertEqual(try Data(contentsOf: destination), payload)
    XCTAssertEqual(
      server.allRangeRequests().sorted { $0.lowerBound < $1.lowerBound },
      [
        Int64(oldBlockSize)...Int64(2 * oldBlockSize - 1),
        Int64(2 * oldBlockSize)...Int64(3 * oldBlockSize - 1),
      ])
  }

  func testDefaultBlockSizes() {
    let mebibyte: Int64 = 1024 * 1024
    let gibibyte: Int64 = 1024 * mebibyte
    XCTAssertEqual(
      SegmentedResumableDownloaderBackend.defaultBlockSize(for: 64 * mebibyte), mebibyte)
    XCTAssertEqual(
      SegmentedResumableDownloaderBackend.defaultBlockSize(for: 512 * mebibyte), 2 * mebibyte)
    XCTAssertEqual(
      SegmentedResumableDownloaderBackend.defaultBlockSize(for: 2 * gibibyte), 16 * mebibyte)
    XCTAssertEqual(
      SegmentedResumableDownloaderBackend.defaultBlockSize(for: 40 * gibibyte), 32 * mebibyte)
  }

  func testSignedURLExpiry() throws {
    let cloudFront = try XCTUnwrap(
      URL(
        string:
          "https://us.aws.cdn.hf.co/xet-bridge-us/abc?X-Xet-Signed=1&Expires=1764518400&Policy=p&Signature=s&Key-Pair-Id=k"
      ))
    XCTAssertEqual(signedURLExpiry(cloudFront), Date(timeIntervalSince1970: 1_764_518_400))
    let s3 = try XCTUnwrap(
      URL(
        string:
          "https://cdn-lfs.hf.co/repos/a/b?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Date=20261130T120000Z&X-Amz-Expires=3600&X-Amz-Signature=s"
      ))
    let signedAt = try XCTUnwrap(
      ISO8601DateFormatter().date(from: "2026-11-30T12:00:00Z"))
    XCTAssertEqual(signedURLExpiry(s3), signedAt.addingTimeInterval(3600))
    for unsigned in [
      "https://static.libnnc.org/model.ckpt",
      "https://cdn.example/a?Expires=-5",
      "https://cdn.example/a?Expires=inf",
      "https://cdn.example/a?Expires=nan",
      "https://cdn.example/a?Expires=1e400",
      "https://cdn.example/a?Expires=99999999999999999999",
      "https://cdn.example/a?X-Amz-Date=20261130T120000Z&X-Amz-Expires=-1",
      "https://cdn.example/a?X-Amz-Date=garbage&X-Amz-Expires=60",
    ] {
      XCTAssertNil(signedURLExpiry(try XCTUnwrap(URL(string: unsigned))), unsigned)
    }

    let now = Date(timeIntervalSince1970: 1_796_050_800)
    func refresh(_ lifetime: TimeInterval) -> TimeInterval? {
      let url = URL(
        string: "https://cdn.example/a?Expires=\(Int(now.timeIntervalSince1970 + lifetime))")!
      return SegmentedResumableDownloaderBackend.refreshDate(
        for: url, resolvedAt: now, leadTime: 300)?.timeIntervalSince(now)
    }
    XCTAssertEqual(refresh(3600), 3300)
    XCTAssertEqual(refresh(120), 60)
    XCTAssertNil(refresh(30))
    XCTAssertNil(refresh(-600))
  }

  func testServerRequestedDelays() {
    let now = Date(timeIntervalSince1970: 1_796_050_800)
    XCTAssertEqual(retryAfterDelay("5", now: now), 5)
    XCTAssertEqual(retryAfterDelay(" 30 ", now: now), 30)
    XCTAssertEqual(retryAfterDelay("100000", now: now), 120)
    XCTAssertEqual(retryAfterDelay("1e400", now: now), nil)
    XCTAssertNil(retryAfterDelay("-1", now: now))
    XCTAssertNil(retryAfterDelay("soon", now: now))
    XCTAssertNil(retryAfterDelay("", now: now))
    // 2026-11-30 15:00:00 GMT is `now`.
    XCTAssertEqual(retryAfterDelay("Mon, 30 Nov 2026 15:00:45 GMT", now: now), 45)
    XCTAssertEqual(retryAfterDelay("Mon, 30 Nov 2026 14:00:00 GMT", now: now), 0)
    XCTAssertEqual(retryAfterDelay("Tue, 01 Dec 2026 15:00:00 GMT", now: now), 120)

    XCTAssertEqual(rateLimitResetDelay("\"resolvers\";r=0;t=7"), 7)
    XCTAssertEqual(rateLimitResetDelay("\"resolvers\";r=0;t=167"), 120)
    XCTAssertNil(rateLimitResetDelay("\"resolvers\";r=2999;t=167"))
    XCTAssertNil(rateLimitResetDelay("\"resolvers\";r=0;t=-3"))
    XCTAssertEqual(rateLimitResetDelay("\"a\";r=4;t=9, \"b\";r=0;t=3"), 3)
  }

  func testCredentialsOnlyGoToTheirOwnHost() throws {
    let original = try XCTUnwrap(URL(string: "https://huggingface.co/a/resolve/main/b"))
    let headers = [
      "Authorization": "Bearer t", "proxy-authorization": "x", "Cookie": "c", "X-Test": "1",
    ]
    XCTAssertEqual(
      RedirectHeaderPolicy.headers(
        headers, for: try XCTUnwrap(URL(string: "https://huggingface.co/c")), original: original),
      headers)
    XCTAssertEqual(
      RedirectHeaderPolicy.headers(
        headers, for: try XCTUnwrap(URL(string: "https://cdn-lfs.hf.co/c")), original: original),
      ["X-Test": "1"])
    XCTAssertEqual(
      RedirectHeaderPolicy.headers(
        headers, for: try XCTUnwrap(URL(string: "http://huggingface.co/c")), original: original),
      ["X-Test": "1"])
  }

  /// Runs `downloader` to the end and returns the error it reported, if any.
  private func download(_ downloader: ResumableDownloader) throws -> Error? {
    let completion = expectation(description: "download-finished")
    let lock = NSLock()
    var reportedError: Error? = nil
    var finished = false
    downloader.resume { _, _, isComplete, error in
      lock.lock()
      defer { lock.unlock() }
      guard !finished, isComplete || error != nil else { return }
      finished = true
      reportedError = error
      completion.fulfill()
    }
    wait(for: [completion], timeout: 60)
    lock.lock()
    defer { lock.unlock() }
    return reportedError
  }

}

private func makePayload(size: Int) -> Data {
  Data((0..<size).map { UInt8($0 % 251) })
}

private final class LocalRangeServer {
  private(set) var url: URL!

  private let payload: Data
  private let chunkDelay: TimeInterval
  private let queue = DispatchQueue(label: "LocalRangeServer", attributes: .concurrent)
  private let listener: NWListener
  private let stateLock = NSLock()
  private var etag = "\"resumable-downloader-test\""
  private let lastModified = "Sun, 29 Mar 2026 00:00:00 GMT"
  private var transientRangeFailuresToInject: Int
  private var shortRangeResponsesToInject: Int
  private var retryableStatusResponsesToInject: Int
  private let redirectTo: URL?
  private let status: Int?
  private var requests: [(method: String, target: String, headers: [String: String])] = []
  /// Appended to `redirectTo` as its query, given the number of the redirect (1, 2, …) and the
  /// request's method, as a signing CDN's fresh signature would be.
  var redirectQuery: ((Int, String) -> String)? = nil
  /// Every request after the first is answered with this status instead of a redirect.
  var statusAfterFirstRequest: Int? = nil
  /// Ranged GETs whose request target contains this are refused (403), as a URL signed for
  /// HEAD only would be.
  var refusesRangeTargetsContaining: String? = nil
  /// Extra header lines on every redirect, for example `RateLimit: …`.
  var redirectHeaders: [String] = []
  private var redirectCount = 0
  /// Statuses (with extra header lines) answered to ranged GETs in order, instead of the range,
  /// once `rangeRequestsBeforeInjection` ranges have been served normally. Status 0 serves that
  /// one normally.
  var rangeStatusesToInject: [(status: Int, headers: [String])] = []
  var rangeRequestsBeforeInjection = 0
  /// After the first injected status the file "changes": HEADs report another ETag.
  var changesETagAfterInjectedStatus = false
  private var injectedStatusDates: [Date] = []
  private var rangeRequestDates: [Date] = []
  /// The first ranged GETs this many are served at `slowChunkDelay` per 64 KiB.
  var slowRangeRequestsToInject = 0
  var slowChunkDelay: TimeInterval = 0
  private var slowedOffsets: [Int64] = []

  private var rangeRequests: [ClosedRange<Int64>] = []
  private var transientFailureOffsets: [Int64] = []
  private var shortResponseOffsets: [Int64] = []
  private var retryableStatusOffsets: [Int64] = []
  private var activeRangeRequests = 0
  private(set) var maxConcurrentRangeRequests = 0
  private(set) var totalRangeBytesServed: Int64 = 0

  init(
    payload: Data, chunkDelay: TimeInterval, transientRangeFailuresToInject: Int = 0,
    shortRangeResponsesToInject: Int = 0, retryableStatusResponsesToInject: Int = 0,
    host: String = "127.0.0.1", redirectTo: URL? = nil, status: Int? = nil
  ) throws {
    self.redirectTo = redirectTo
    self.status = status
    self.payload = payload
    self.chunkDelay = chunkDelay
    self.transientRangeFailuresToInject = transientRangeFailuresToInject
    self.shortRangeResponsesToInject = shortRangeResponsesToInject
    self.retryableStatusResponsesToInject = retryableStatusResponsesToInject
    listener = try NWListener(using: .tcp, on: .any)

    let ready = DispatchSemaphore(value: 0)
    listener.stateUpdateHandler = { state in
      if case .ready = state {
        ready.signal()
      }
    }
    listener.newConnectionHandler = { [weak self] connection in
      self?.handle(connection)
    }
    listener.start(queue: queue)
    _ = ready.wait(timeout: .now() + 5)
    guard let port = listener.port else {
      throw XCTSkip("Failed to acquire local listener port")
    }
    url = URL(string: "http://\(host):\(port.rawValue)/payload.bin")!
  }

  func stop() {
    listener.cancel()
  }

  func recordedRequests() -> [(method: String, target: String, headers: [String: String])] {
    stateLock.lock()
    defer {
      stateLock.unlock()
    }
    return requests
  }

  func rangeRequestCount(forStartOffset startOffset: Int64) -> Int {
    stateLock.lock()
    defer {
      stateLock.unlock()
    }
    return rangeRequests.filter { $0.lowerBound == startOffset }.count
  }

  func injectedStatusTimes() -> [Date] {
    stateLock.lock()
    defer {
      stateLock.unlock()
    }
    return injectedStatusDates
  }

  func rangeRequestTimes() -> [Date] {
    stateLock.lock()
    defer {
      stateLock.unlock()
    }
    return rangeRequestDates
  }

  func slowedStartOffsets() -> [Int64] {
    stateLock.lock()
    defer {
      stateLock.unlock()
    }
    return slowedOffsets
  }

  func allRangeRequests() -> [ClosedRange<Int64>] {
    stateLock.lock()
    defer {
      stateLock.unlock()
    }
    return rangeRequests
  }

  func transientFailureStartOffsets() -> [Int64] {
    stateLock.lock()
    defer {
      stateLock.unlock()
    }
    return transientFailureOffsets
  }

  func shortResponseStartOffsets() -> [Int64] {
    stateLock.lock()
    defer {
      stateLock.unlock()
    }
    return shortResponseOffsets
  }

  func retryableStatusStartOffsets() -> [Int64] {
    stateLock.lock()
    defer {
      stateLock.unlock()
    }
    return retryableStatusOffsets
  }

  private func handle(_ connection: NWConnection) {
    connection.start(queue: queue)
    receiveRequest(on: connection, buffer: Data())
  }

  private func receiveRequest(on connection: NWConnection, buffer: Data) {
    connection.receive(minimumIncompleteLength: 1, maximumLength: 64 * 1024) {
      [weak self] content, _, isComplete, _ in
      guard let self else { return }
      var buffer = buffer
      if let content {
        buffer.append(content)
      }
      if let headerRange = buffer.range(of: Data("\r\n\r\n".utf8)) {
        self.respond(to: buffer.subdata(in: 0..<headerRange.upperBound), on: connection)
        return
      }
      if isComplete {
        connection.cancel()
        return
      }
      self.receiveRequest(on: connection, buffer: buffer)
    }
  }

  private func respond(to requestData: Data, on connection: NWConnection) {
    guard let request = String(data: requestData, encoding: .utf8) else {
      connection.cancel()
      return
    }
    let lines = request.components(separatedBy: "\r\n")
    guard let requestLine = lines.first, !requestLine.isEmpty else {
      connection.cancel()
      return
    }

    let components = requestLine.split(separator: " ")
    guard components.count >= 2 else {
      connection.cancel()
      return
    }

    let method = String(components[0])
    let target = String(components[1])
    let headers = Dictionary(
      uniqueKeysWithValues: lines.dropFirst().compactMap { line -> (String, String)? in
        guard let separator = line.firstIndex(of: ":") else { return nil }
        let key = line[..<separator].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let value = line[line.index(after: separator)...].trimmingCharacters(
          in: .whitespacesAndNewlines)
        return (key, value)
      })
    stateLock.lock()
    requests.append((method, target, headers))
    redirectCount += 1
    let redirectNumber = redirectCount
    stateLock.unlock()
    if let statusAfterFirstRequest, redirectNumber > 1 {
      let response = "HTTP/1.1 \(statusAfterFirstRequest) Refused\r\nContent-Length: 0\r\n\r\n"
      connection.send(
        content: Data(response.utf8),
        completion: .contentProcessed { _ in connection.cancel() })
      return
    }
    if let redirectTo {
      var location = redirectTo.absoluteString
      if let redirectQuery {
        location += "?" + redirectQuery(redirectNumber, method)
      }
      let extraHeaders = redirectHeaders.map { $0 + "\r\n" }.joined()
      let response =
        "HTTP/1.1 302 Found\r\nLocation: \(location)\r\n\(extraHeaders)Content-Length: 0\r\n\r\n"
      connection.send(
        content: Data(response.utf8),
        completion: .contentProcessed { _ in connection.cancel() })
      return
    }
    if let status {
      let response =
        "HTTP/1.1 \(status) Error\r\nContent-Length: 5\r\n\r\n" + (method == "HEAD" ? "" : "error")
      connection.send(
        content: Data(response.utf8),
        completion: .contentProcessed { _ in connection.cancel() })
      return
    }

    let fullRange = 0...Int64(payload.count - 1)
    let hasRangeHeader = headers["range"] != nil
    let range = headers["range"].flatMap { parseRange($0, totalLength: payload.count) } ?? fullRange
    let isRangeResponse = hasRangeHeader && range != fullRange
    if isRangeResponse {
      stateLock.lock()
      rangeRequestDates.append(Date())
      var injected: (status: Int, headers: [String])? = nil
      if rangeRequestsBeforeInjection > 0 {
        rangeRequestsBeforeInjection -= 1
      } else if !rangeStatusesToInject.isEmpty {
        let next = rangeStatusesToInject.removeFirst()
        if next.status != 0 {
          injected = next
          injectedStatusDates.append(Date())
          if changesETagAfterInjectedStatus {
            etag = "\"resumable-downloader-test-changed\""
          }
        }
      }
      if injected == nil, let refused = refusesRangeTargetsContaining, target.contains(refused) {
        injected = (403, [])
      }
      stateLock.unlock()
      if let injected {
        let extraHeaders = injected.headers.map { $0 + "\r\n" }.joined()
        let response =
          "HTTP/1.1 \(injected.status) Injected\r\n\(extraHeaders)Content-Length: 0\r\n\r\n"
        connection.send(
          content: Data(response.utf8),
          completion: .contentProcessed { _ in connection.cancel() })
        return
      }
    }
    var body = payload.subdata(in: Int(range.lowerBound)..<(Int(range.upperBound) + 1))
    var responseRange = range
    var shouldInjectShortResponse = false
    var shouldInjectRetryableStatus = false
    if isRangeResponse {
      stateLock.lock()
      if shortRangeResponsesToInject > 0 {
        shortRangeResponsesToInject -= 1
        shortResponseOffsets.append(range.lowerBound)
        shouldInjectShortResponse = true
      } else if retryableStatusResponsesToInject > 0 {
        retryableStatusResponsesToInject -= 1
        retryableStatusOffsets.append(range.lowerBound)
        shouldInjectRetryableStatus = true
      }
      stateLock.unlock()
    }
    if shouldInjectShortResponse {
      let shortLength = max(1, body.count / 2)
      body = body.subdata(in: 0..<shortLength)
      responseRange = range.lowerBound...(range.lowerBound + Int64(shortLength) - 1)
    } else if shouldInjectRetryableStatus {
      body = Data()
    }

    var responseHeaders: String
    if shouldInjectRetryableStatus {
      responseHeaders = "HTTP/1.1 503 Service Unavailable\r\n"
    } else {
      responseHeaders =
        isRangeResponse ? "HTTP/1.1 206 Partial Content\r\n" : "HTTP/1.1 200 OK\r\n"
    }
    responseHeaders += "Accept-Ranges: bytes\r\n"
    responseHeaders += "Content-Length: \(body.count)\r\n"
    stateLock.lock()
    let currentETag = etag
    stateLock.unlock()
    responseHeaders += "ETag: \(currentETag)\r\n"
    responseHeaders += "Last-Modified: \(lastModified)\r\n"
    if isRangeResponse && !shouldInjectRetryableStatus {
      responseHeaders +=
        "Content-Range: bytes \(responseRange.lowerBound)-\(responseRange.upperBound)/\(payload.count)\r\n"
    }
    responseHeaders += "\r\n"

    if isRangeResponse {
      stateLock.lock()
      rangeRequests.append(range)
      activeRangeRequests += 1
      maxConcurrentRangeRequests = max(maxConcurrentRangeRequests, activeRangeRequests)
      totalRangeBytesServed += Int64(body.count)
      stateLock.unlock()
    }

    let headerData = Data(responseHeaders.utf8)
    var bodyChunkDelay = chunkDelay
    if isRangeResponse {
      stateLock.lock()
      if slowRangeRequestsToInject > 0 {
        slowRangeRequestsToInject -= 1
        slowedOffsets.append(range.lowerBound)
        bodyChunkDelay = slowChunkDelay
      }
      stateLock.unlock()
    }
    let shouldInjectTransientFailure: Bool
    if isRangeResponse {
      stateLock.lock()
      if transientRangeFailuresToInject > 0 {
        transientRangeFailuresToInject -= 1
        transientFailureOffsets.append(range.lowerBound)
        shouldInjectTransientFailure = true
      } else {
        shouldInjectTransientFailure = false
      }
      stateLock.unlock()
    } else {
      shouldInjectTransientFailure = false
    }
    connection.send(
      content: headerData,
      completion: .contentProcessed { [weak self] error in
        guard let self else { return }
        if error != nil {
          self.finish(connection: connection, isRangeResponse: isRangeResponse)
          return
        }
        if shouldInjectTransientFailure {
          self.finish(connection: connection, isRangeResponse: isRangeResponse)
          return
        }
        if shouldInjectRetryableStatus {
          self.finish(connection: connection, isRangeResponse: isRangeResponse)
          return
        }
        if method == "HEAD" {
          self.finish(connection: connection, isRangeResponse: isRangeResponse)
          return
        }
        self.sendBody(
          body, on: connection, offset: 0, chunkDelay: bodyChunkDelay,
          isRangeResponse: isRangeResponse)
      })
  }

  private func sendBody(
    _ body: Data, on connection: NWConnection, offset: Int, chunkDelay: TimeInterval,
    isRangeResponse: Bool
  ) {
    guard offset < body.count else {
      finish(connection: connection, isRangeResponse: isRangeResponse)
      return
    }
    let end = min(offset + 64 * 1024, body.count)
    let chunk = body.subdata(in: offset..<end)
    connection.send(
      content: chunk,
      completion: .contentProcessed { [weak self] error in
        guard let self else { return }
        if error != nil {
          self.finish(connection: connection, isRangeResponse: isRangeResponse)
          return
        }
        if chunkDelay > 0 {
          Thread.sleep(forTimeInterval: chunkDelay)
        }
        self.sendBody(
          body, on: connection, offset: end, chunkDelay: chunkDelay,
          isRangeResponse: isRangeResponse)
      })
  }

  private func finish(connection: NWConnection, isRangeResponse: Bool) {
    if isRangeResponse {
      stateLock.lock()
      activeRangeRequests -= 1
      stateLock.unlock()
    }
    connection.cancel()
  }

  private func parseRange(_ value: String, totalLength: Int) -> ClosedRange<Int64>? {
    guard value.hasPrefix("bytes=") else { return nil }
    let rangeComponents = value.dropFirst("bytes=".count).split(separator: "-", maxSplits: 1)
    guard rangeComponents.count == 2,
      let lowerBound = Int64(rangeComponents[0]),
      let upperBound = Int64(rangeComponents[1]),
      lowerBound >= 0,
      upperBound >= lowerBound,
      upperBound < Int64(totalLength)
    else {
      return nil
    }
    return lowerBound...upperBound
  }
}
