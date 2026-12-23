# Truck Detection and Clip Recorder

**English** · [Deutsch](README.de.md)

Detects trucks in a video with YOLOv8, follows each one with ByteTrack, and saves a separate video clip for every truck.

## How it works

1. YOLOv8 detects vehicles in every frame.
2. ByteTrack gives each truck a number and keeps it across frames.
3. A short memory of earlier frames is added to the start of the clip, so the arrival of the truck is visible too.
4. If a truck disappears briefly, a grace period prevents a second clip from being started.
5. The complete video with all markings is saved as well.

**Stack:** Python, Ultralytics YOLOv8, ByteTrack, supervision, OpenCV

## Run it

Install the packages and [ByteTrack](https://github.com/ifzhang/ByteTrack):

```bash
pip install ultralytics supervision onemetric opencv-python scipy
```

Set the input and output paths in `truck_detection_final_updated_1.6.py`, because they point to local folders. Then run the file.

This is a script from 2023. It uses an old version of `supervision`, so newer versions may need changes.
