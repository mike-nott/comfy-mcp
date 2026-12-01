import pytest

from comfy_mcp.recipes import minimax_h3_image as h3i

OPTS = h3i.Options()


def test_text_graph():
    g = h3i.text_graph(OPTS, prompt="a fox", negative="ignored", width=1024, height=768, seed=5, steps=6, cfg=1.0, count=1)
    assert g["1"]["inputs"]["unet_name"] == OPTS.diffusion_model
    assert g["2"]["inputs"] == {"clip_name": OPTS.text_encoder, "type": "minimax", "device": "default"}
    assert g["5"] == {"class_type": "MiniMaxH3ImageConditioning", "inputs": {"clip": ["2", 0], "prompt": "a fox", "width": 1024, "height": 768}}
    assert g["6"] == {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}}
    k = g["7"]["inputs"]
    assert (k["steps"], k["cfg"], k["sampler_name"], k["scheduler"], k["seed"]) == (6, 1.0, "euler", "simple", 5)
    assert k["positive"] == ["5", 0] and k["negative"] == ["6", 0] and k["latent_image"] == ["5", 1]
    assert g[h3i.SAVE_NODE]["class_type"] == "SaveImageWebsocket" and "4" not in g
    assert not any(node["class_type"] == "SaveImage" for node in g.values())


def test_batch_and_edit():
    g = h3i.text_graph(OPTS, prompt="p", negative="", width=1024, height=1024, seed=1, steps=6, cfg=1.0, count=3)
    assert g["4"] == {"class_type": "RepeatLatentBatch", "inputs": {"samples": ["5", 1], "amount": 3}} and g["7"]["inputs"]["latent_image"] == ["4", 0]
    refs = [h3i.Reference(f"mcp-{i}.png [temp]", 512, 512) for i in range(2)]
    g = h3i.edit_graph(OPTS, instruction="Edit <Picture 1>", negative="", references=refs, width=512, height=512, seed=1, steps=6, cfg=1.0, count=1)
    assert g["5"]["inputs"]["vae"] == ["3", 0] and g["5"]["inputs"]["images.image_1"] == ["20", 0] and g["5"]["inputs"]["images.image_2"] == ["21", 0]
    assert g["21"] == {"class_type": "LoadImage", "inputs": {"image": "mcp-1.png [temp]"}}
    with pytest.raises(ValueError, match="1 to 4"):
        h3i.edit_graph(OPTS, instruction="x", negative="", references=refs * 3, width=512, height=512, seed=1, steps=6, cfg=1.0, count=1)


def test_canvas_and_declarations():
    assert h3i.canvas(None, None, aspect=None, max_pixels=OPTS.max_pixels) == (1024, 1024)
    assert h3i.canvas(2048, 2048, aspect=None, max_pixels=OPTS.max_pixels) == (2048, 2048)
    assert h3i.canvas(None, None, aspect="landscape", max_pixels=OPTS.max_pixels) == (1344, 768)
    assert h3i.required_files(OPTS)[("CLIPLoader", "clip_name")] == [OPTS.text_encoder]
    assert "MiniMaxH3ImageConditioning" in h3i.all_required_nodes(OPTS) and h3i.MEDIA == "image" and h3i.MAX_REFERENCES == 4
