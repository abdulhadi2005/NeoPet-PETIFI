#include <WiFi.h>
#include <PubSubClient.h>

//WIFI CONFIGURATION
const char* ssid = "Your_WIFI_SSID";
const char* password = "Your_WIFI_Password";

//MQTT CONFIGURATION
const char* mqtt_server = "Your Laptop Local IP Address"; IP4
const int mqtt_port = 1883;
const char* command_topic = "robot/command";
const char* buzzer_topic = "robot/buzzer";

// Pin Numbers
// Motor Driver (L298N)
#define ENA 22  
#define IN1 4   
#define IN2 5   
#define IN3 18  
#define IN4 19  
#define ENB 21  

// Ultrasonic Sensor
#define TRIGGER_PIN 15  
#define ECHO_PIN 2     

// Buzzer Pin
#define BUZZER_PIN 13   

// Threshholds
const int MAX_DISTANCE = 300;     
const int OBSTACLE_DISTANCE_CM = 15; 

// Time duration for obstacle avoidance
const long AVOIDANCE_TURN_TIME_MS = 1000;    
const long AVOIDANCE_MOVE_TIME_MS = 1500;   
const long AVOIDANCE_COOLDOWN_MS = 2000; 

//STATE VARIABLES 
WiFiClient espClient;
PubSubClient client(espClient);
String current_command = "STOP"; 
bool is_buzzer_active = false;
long last_avoidance_time = 0;
bool is_performing_evasion = false; 

//MOTOR CONTROL FUNCTIONS

void setMotorSpeed(int speedA, int speedB) {
    digitalWrite(ENA, HIGH); 
    digitalWrite(ENB, HIGH); 
}

void moveForward() {
    current_command = "MOVE";
    setMotorSpeed(HIGH, HIGH);
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, HIGH);
    digitalWrite(IN3, HIGH);
    digitalWrite(IN4, LOW);
    Serial.println("Command: MOVE FORWARD");
}

void turnLeft() {
    current_command = "LEFT";
    setMotorSpeed(HIGH, HIGH);
    digitalWrite(IN1, HIGH);
    digitalWrite(IN2, LOW);
    digitalWrite(IN3, HIGH);
    digitalWrite(IN4, LOW);
    Serial.println("Command: TURN LEFT");
}

void turnRight() {
    current_command = "RIGHT";
    setMotorSpeed(HIGH, HIGH);
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, HIGH);
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, HIGH);
    Serial.println("Command: TURN RIGHT");
}

void stopRobot() {
    current_command = "STOP";
    digitalWrite(IN1, LOW);
    digitalWrite(IN2, LOW);
    digitalWrite(IN3, LOW);
    digitalWrite(IN4, LOW);
    Serial.println("Command: STOP");
}

void activateBuzzer(bool on) {
    is_buzzer_active = on;
    if (on) {
        digitalWrite(BUZZER_PIN, HIGH); 
        Serial.println("Buzzer ON");
    } else {
        digitalWrite(BUZZER_PIN, LOW); 
        Serial.println("Buzzer OFF");
    }
}

//Obstacle Encounter sequence
void performEvasion(bool prefer_right) {
    is_performing_evasion = true; 
    stopRobot(); 
    delay(100);
    
    Serial.println("Obstacle detected. Evasion started.");
    
    // Turn 90 degrees
    if (prefer_right) {
        turnRight();
    } else {
        turnLeft();
    }
    delay(AVOIDANCE_TURN_TIME_MS); 
    stopRobot();
    delay(100);
    
    // Move Straight
    moveForward();
    delay(AVOIDANCE_MOVE_TIME_MS); 
    stopRobot(); 
    
    last_avoidance_time = millis();
    is_performing_evasion = false; 
    Serial.println("Evasion Complete.");
}

//Ultrasonic sensor function
long measureDistanceCm() {
    digitalWrite(TRIGGER_PIN, LOW);
    delayMicroseconds(2);
    digitalWrite(TRIGGER_PIN, HIGH);
    delayMicroseconds(10);
    digitalWrite(TRIGGER_PIN, LOW);

    long duration = pulseIn(ECHO_PIN, HIGH);
    long distance_cm = duration * 0.034 / 2;
    
    if (distance_cm == 0 || distance_cm > MAX_DISTANCE) {
        return MAX_DISTANCE;
    }
    return distance_cm;
}

void obstacleAvoidanceLogic() {
    if (current_command == "MOVE" && !is_performing_evasion && 
        (millis() - last_avoidance_time > AVOIDANCE_COOLDOWN_MS)) { 
        
        long distance = measureDistanceCm();
        
        if (distance < OBSTACLE_DISTANCE_CM) {
            performEvasion(false); // Default Left Turn evasion
        }
    }
}

// MQTT Callback
void callback(char* topic, byte* payload, unsigned int length) {
    String message = "";
    for (int i = 0; i < length; i++) {
        message += (char)payload[i];
    }

    Serial.print("Msg: "); Serial.println(message);

    if (String(topic) == command_topic) {
        if (is_performing_evasion) return; 

        if (!is_buzzer_active) {
            if (message == "MOVE") {
                moveForward(); 
            } else if (message == "LEFT") {
                turnLeft(); 
            } else if (message == "RIGHT") {
                turnRight(); 
            } else if (message == "STOP") {
                stopRobot();
            }
        }
    } else if (String(topic) == buzzer_topic) {
        if (message == "ON") {
            activateBuzzer(true);
            stopRobot(); 
        } else if (message == "OFF") {
            activateBuzzer(false);
        }
    }
}

void setup_wifi() {
    delay(10);
    WiFi.begin(ssid, password);
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.println("WiFi Connected.");
}

void reconnect() {
    while (!client.connected()) {
        if (client.connect("ESP32_Robot_Client")) {
            client.subscribe(command_topic);
            client.subscribe(buzzer_topic);
        } else {
            delay(5000);
        }
    }
}

void setup() {
    Serial.begin(115200);
    
    pinMode(ENA, OUTPUT); pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
    pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT); pinMode(ENB, OUTPUT);
    pinMode(BUZZER_PIN, OUTPUT);
    pinMode(TRIGGER_PIN, OUTPUT); pinMode(ECHO_PIN, INPUT);
    
    stopRobot(); 
    activateBuzzer(false);
    setup_wifi();
    client.setServer(mqtt_server, mqtt_port);
    client.setCallback(callback);
}

void loop() {
    if (!client.connected()) reconnect();
    client.loop();
    obstacleAvoidanceLogic();
    delay(50); 
}