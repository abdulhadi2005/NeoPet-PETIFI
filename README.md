### NeoPet PETiFI

1. Recognizes Owners
2. Follows Owners' Gestures
3. Intruder Alert Mode
4. QR Code Recognition (if someone is not owner but still authorized by owner having a QR code ID)

## Python Version 3.10 (Donot use other latest versions)

## Install Requirements 
run "pip install -r requirements.txt"

## Install MQTT with Mosquitto Broker
Available on any open source platform online

Open Windows Terminal and Navigate to Mosquitto Directory
run ".\mosquitto.exe -v -c .\mosquitto.conf"

## For Training on a specific Face
run "cd src"
    "python capture_images.py"
    "python build_embeddings.py"

## Gesture Training 
Already done on four gestures:
1. Left on finger pointing left
2. Right on finger pointing right
3. Forward on straight palm
4. Stop on fist

For training on any other gesture
run "python data_collection.py"
run "python training.py"

## QR Code Training
Already Done on 3 Sample Codes         

## Start the Final Overall System
run "python main.py"

## Flow
if face_recognized:
   if gesture recognized:
       robot moves in that direction
else:
   if QR_code recognized:          (in few seconds after face recognition fails)
      if gesture_recognized:
        robot moves in that direction
   else:
       buzzer rings                (intruder alert mode)

## Hardware Requirements
1. ESP32
2. DC Motors with Tires (Complete RC Car Chassis Kit)
3. Breadboard
4. Ultrasonic Sensor (HC-SR04)
4. Motor Driver (L298N)
5. Battery (Lithium/Cells)
6. Jumper Wires

## Changes in Code
1. ESP32 Code
Change Wifi, Password and IP Address
2. main.py
Change IP Address

