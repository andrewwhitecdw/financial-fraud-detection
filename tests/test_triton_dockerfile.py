import pathlib
import re


def test_pytorch_install_includes_pytorch_channel():
    dockerfile = pathlib.Path(__file__).parent.parent / "triton" / "Dockerfile"
    assert dockerfile.exists(), "triton/Dockerfile not found"
    text = dockerfile.read_text()
    match = re.search(
        r"RUN\s+conda\s+install\s+--override-channels\s+(.*?)\n\s+pytorch=2\.7\.0=\*cuda126\*",
        text,
        re.DOTALL,
    )
    assert match, "PyTorch conda install command not found"
    channels = match.group(1)
    assert "-c pytorch" in channels, "pytorch channel missing from PyTorch install"
