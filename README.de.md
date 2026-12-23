# Lkw-Erkennung mit Einzelaufnahmen

[English](README.md) · **Deutsch**

Erkennt Lkw in einem Video mit YOLOv8, verfolgt jeden mit ByteTrack und speichert für jeden Lkw einen eigenen Videoclip.

## So funktioniert es

1. YOLOv8 erkennt Fahrzeuge in jedem Bild.
2. ByteTrack gibt jedem Lkw eine Nummer und behält sie über die Bilder hinweg bei.
3. Ein kurzer Speicher früherer Bilder wird an den Anfang des Clips gesetzt, damit auch die Ankunft des Lkw zu sehen ist.
4. Verschwindet ein Lkw kurz, verhindert eine Wartezeit, dass ein zweiter Clip beginnt.
5. Zusätzlich wird das gesamte Video mit allen Markierungen gespeichert.

**Technik:** Python, Ultralytics YOLOv8, ByteTrack, supervision, OpenCV

## Starten

Die Pakete und [ByteTrack](https://github.com/ifzhang/ByteTrack) installieren:

```bash
pip install ultralytics supervision onemetric opencv-python scipy
```

In `truck_detection_final_updated_1.6.py` die Pfade für Eingabe und Ausgabe anpassen, denn sie zeigen auf lokale Ordner. Danach die Datei ausführen.

Das Skript stammt aus dem Jahr 2023 und nutzt eine alte Version von `supervision`. Neuere Versionen können Anpassungen erfordern.
