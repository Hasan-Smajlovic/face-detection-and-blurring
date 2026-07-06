import mediapipe as mp

print("Version:", mp.__version__)
print("File:", mp.__file__)
print("Has solutions:", hasattr(mp, "solutions"))
print(dir(mp))