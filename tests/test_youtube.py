from sitewatch.media import _open_error, _parse_stream_info
from sitewatch.youtube import _stream_url


def test_stream_url_prefers_720p_live_stream():
    info = {
        "formats": [
            {"url": "http://low", "vcodec": "avc1", "height": 144, "ext": "mp4", "protocol": "m3u8_native"},
            {"url": "http://mid", "vcodec": "avc1", "height": 720, "ext": "mp4", "protocol": "m3u8_native"},
            {"url": "http://high", "vcodec": "avc1", "height": 1080, "ext": "mp4", "protocol": "m3u8_native"},
        ]
    }
    assert _stream_url(info) == "http://mid"


def test_stream_info_reads_video_size():
    blob = b"Stream #0:0: Video: h264, yuv420p, 1280x720, 30 fps, 30 tbr\n"
    assert _parse_stream_info(blob) == (1280, 720, 30.0)


def test_network_open_error_hides_the_stream_url():
    message = _open_error("https://manifest.googlevideo.com/api/manifest/hls_playlist/very-long")
    assert "googlevideo" not in message
    assert "유튜브" in message
