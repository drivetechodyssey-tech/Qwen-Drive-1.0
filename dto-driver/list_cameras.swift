// macOS 카메라 목록 — OpenCV 의 AVFoundation 백엔드가 장치를 여는 그 배열을 그대로 물어본다.
// (cap_avfoundation_mac.mm 이 devices(for:.video) 에 devices(for:.muxed) 를 이어붙여 쓴다.)
// ffmpeg 의 -list_devices 는 다른 API(DiscoverySession)라 순서가 어긋나고 Desk View 까지 섞인다.
// 출력: 한 줄에 "인덱스\t이름\t고유ID".
import AVFoundation
let devices = AVCaptureDevice.devices(for: .video) + AVCaptureDevice.devices(for: .muxed)
for (i, d) in devices.enumerated() {
    print("\(i)\t\(d.localizedName)\t\(d.uniqueID)")
}
