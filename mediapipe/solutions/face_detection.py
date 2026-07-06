from dataclasses import dataclass

import cv2


@dataclass
class RelativeBoundingBox:
    xmin: float
    ymin: float
    width: float
    height: float


@dataclass
class LocationData:
    relative_bounding_box: RelativeBoundingBox


@dataclass
class Detection:
    score: float
    location_data: LocationData


@dataclass
class FaceDetectionResult:
    detections: list[Detection]


class FaceDetection:
    def __init__(self, model_selection=0, min_detection_confidence=0.5):
        self.model_selection = model_selection
        self.min_detection_confidence = min_detection_confidence
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def process(self, image_rgb):
        if image_rgb is None:
            return FaceDetectionResult(detections=[])

        gray_image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        faces = self._cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5)
        image_height, image_width = image_rgb.shape[:2]
        detections = []

        for x, y, width, height in faces:
            detections.append(
                Detection(
                    score=0.99,
                    location_data=LocationData(
                        relative_bounding_box=RelativeBoundingBox(
                            xmin=x / image_width,
                            ymin=y / image_height,
                            width=width / image_width,
                            height=height / image_height,
                        )
                    ),
                )
            )

        return FaceDetectionResult(detections=detections)
