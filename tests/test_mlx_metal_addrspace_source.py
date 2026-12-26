# SPDX-License-Identifier: AGPL-3.0-only
import re
from pathlib import Path

_MLX = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "mlx"


def test_cooperative_tensor_operand_types_drop_the_thread_address_space():
    # Metal 4.1 decltype keeps `thread`; MPP rejects it
    bare = []
    for path in sorted(_MLX.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"get_destination_cooperative_tensor<", text):
            depth, end = 1, match.end()
            while depth and end < len(text):
                depth += {"<": 1, ">": -1}.get(text[end], 0)
                end += 1
            arguments = text[match.end():end - 1]
            for use in re.finditer(r"decltype\(", arguments):
                if not arguments[:use.start()].endswith("remove_addrspace_t<"):
                    line = text.count("\n", 0, match.start()) + 1
                    bare.append(f"{path.name}:{line}: {arguments.strip()}")
    assert not bare, "wrap in metal::remove_addrspace_t<...>:\n" + "\n".join(bare)
