// macOS 카메라 목록 — OpenCV 가 번호로 여는 그 순서 그대로.
// OpenCV(modules/videoio/src/cap_avfoundation_mac.mm, 4.13)는 devicesWithMediaType:Video + Muxed 를 받은 뒤
// **uniqueID 문자열 순으로 정렬**해서 cameraNum 번째를 연다("Preserve devices ordering on the system").
// 정렬 전 순서는 장치가 붙었다 떨어질 때마다 바뀐다(실측 2026-09-11: 한 시간 사이 맥북이 1→2, Insta360 이 0→3).
// 정렬을 빼먹으면 이름표가 어긋난다 — 맥북 카메라에 "Insta360" 이 붙었던 게 그 사고.
// ffmpeg 의 -list_devices 는 다른 API(DiscoverySession)라 순서가 어긋나고 Desk View 까지 섞인다.
// 출력: 한 줄에 "인덱스\t이름\t고유ID".
import AVFoundation
let devices = (AVCaptureDevice.devices(for: .video) + AVCaptureDevice.devices(for: .muxed))
    .sorted { $0.uniqueID.compare($1.uniqueID) == .orderedAscending }   // NSString compare: — OpenCV 와 같은 비교
for (i, d) in devices.enumerated() {
    print("\(i)\t\(d.localizedName)\t\(d.uniqueID)")
}
