import os
import cv2
import numpy as np

# Попытка импортировать YOLO
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # В случае ошибки при импорте, YOLO остается None

class Detector:
    def __init__(self):
        if YOLO is None:
            raise ImportError("Не удалось загрузить модуль YOLO. Пожалуйста, установите библиотеку ultralytics.")
        
        # Загружаем обе модели, проверяем их наличие
        try:
            self.model1 = YOLO('my_model.pt')  # Первая модель
            self.model2 = YOLO('my_model_railwayv5.pt')  # Вторая модель
        except Exception as e:
            raise RuntimeError(f"Ошибка при загрузке моделей: {e}")

    def process_frame(self, frame):
        # Обработка кадра с обеими моделями
        try:
            results1 = self.model1(frame, conf=0.5, verbose=False)
            annotated_frame1 = results1[0].plot()

            results2 = self.model2(frame, conf=0.5, verbose=False)
            annotated_frame2 = results2[0].plot()

            # Объединяем результаты с обеих моделей
            combined_frame = cv2.addWeighted(annotated_frame1, 0.5, annotated_frame2, 0.5, 0)

            return combined_frame
        except Exception as e:
            raise RuntimeError(f"Ошибка при обработке кадра: {e}")

if __name__ == '__main__':
    print('detection module loaded. Use Detector class from your application.')
