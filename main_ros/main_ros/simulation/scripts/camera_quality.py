"""
camera_quality.py — a sharp sim camera image (Isaac Sim RTX): DLAA instead of DLSS
==================================================================================
By default Isaac's RTX renderer uses DLSS (/rtx/post/aa/op = 3, DLSS mode Auto): it
renders each camera at a LOWER resolution and upscales it with a network. A 640 x 480
camera then looks soft and smeared next to the real one, although both are 640 x 480,
and the box detector and the QR reader get that soft image. DLAA (op = 4) uses the
same network at the camera's NATIVE resolution: the image is as sharp as 640 x 480
allows. (Isaac Lab's rendering guide recommends DLAA for low-resolution cameras.)

Three ways, pick one:
  * Window > Script Editor, open this file, Run (once per Isaac session). It also
    writes the values into the open world's render settings: Ctrl+S keeps them there.
  * Start Isaac with them:  ./isaac-sim.sh --/rtx/post/aa/op=4 --/rtx/post/dlss/execMode=2
  * Render Settings window: the anti-aliasing / super-resolution mode -> DLAA.

DLAA renders every frame at full resolution: a bit more GPU time per frame (the sim may
run slightly slower than with DLSS).
"""
# Author: Raymundo Gomez

import carb.settings

SETTINGS = {
    '/rtx/post/aa/op': 4,             # 3 = DLSS (default), 4 = DLAA (native resolution)
    '/rtx/post/dlss/execMode': 2,     # should DLSS be chosen again: Quality, not Auto
}


def main():
    s = carb.settings.get_settings()
    for key, value in SETTINGS.items():
        old = s.get(key)
        s.set(key, value)
        print(f'{key}: {old} -> {value}')
    try:
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            print('no stage open: the session uses DLAA, nothing written to a world file')
            return
        layer = stage.GetRootLayer()
        data = dict(layer.customLayerData)
        rs = dict(data.get('renderSettings', {}))
        for key, value in SETTINGS.items():
            rs[key.strip('/').replace('/', ':')] = value
        data['renderSettings'] = rs
        layer.customLayerData = data
        print('the world\'s render settings say DLAA now: save it (Ctrl+S) to keep that')
    except Exception as exc:                  # noqa: BLE001
        print(f'world file not updated ({exc}); this session uses DLAA')


main()
