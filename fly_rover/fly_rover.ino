// Arduino-ESP32, ESP32-S3. Board acts as a local Wi-Fi access point.
#include <WiFi.h>
const char* PASSWORD = "CHANGE_ME"; // local only, use a unique password
const int IN1=4, IN2=5, IN3=6, IN4=7, EN_L=8, EN_R=9;
const int TRIG=10, ECHO=11, ARM=12; // hold momentary switch to ground
WiFiServer server(5050);
WiFiClient client;
unsigned long connectedAt, sentAt, lastGood;
unsigned long seq=0;
bool waiting=false, ready=false;
int rangeCm=0;
char buffer[32];
size_t pos=0;

void halt() {
  digitalWrite(EN_L, LOW);
  digitalWrite(EN_R, LOW);
  for (int pin : {IN1,IN2,IN3,IN4}) digitalWrite(pin, LOW);
}

void drive(char cmd) {
  halt();
  if (digitalRead(ARM)!=LOW || rangeCm<=12 || rangeCm>400) return;
  if (cmd=='F' && rangeCm<=32) return;
  if (cmd!='L' && cmd!='R' && cmd!='F') return;
  delay(3);
  digitalWrite(cmd=='L'?IN2:IN1,HIGH);
  digitalWrite(cmd=='R'?IN4:IN3,HIGH);
  digitalWrite(EN_L,HIGH);
  digitalWrite(EN_R,HIGH);
}

int sense() {
  digitalWrite(TRIG,LOW); delayMicroseconds(3);
  digitalWrite(TRIG,HIGH); delayMicroseconds(10); digitalWrite(TRIG,LOW);
  return int(pulseIn(ECHO,HIGH,25000UL)/58UL);
}

void setup() {
  for (int pin : {EN_L,EN_R,IN1,IN2,IN3,IN4,TRIG}) {
    pinMode(pin,OUTPUT); digitalWrite(pin,LOW);
  }
  pinMode(ARM,INPUT_PULLUP); pinMode(ECHO,INPUT);
  halt();
  if (!strcmp(PASSWORD,"CHANGE_ME") || strlen(PASSWORD)<12) return;
  WiFi.mode(WIFI_AP);
  if (WiFi.softAP("Fly-Rover",PASSWORD,1,0,1)) { server.begin(); ready=true; }
}

void dropLink() {
  halt(); client.stop(); waiting=false; pos=0;
}

void loop() {
  if (!ready) { halt(); delay(50); return; }
  if (!client.connected()) {
    halt();
    client=server.available();
    if (!client) { delay(5); return; }
    client.setNoDelay(true);
    connectedAt=millis(); sentAt=connectedAt-80;
    lastGood=connectedAt; waiting=false; pos=0;
  }
  unsigned long now=millis();
  if (digitalRead(ARM)!=LOW || now-lastGood>180) halt();
  if (now-connectedAt>=30000 || (waiting && now-sentAt>150)) {
    dropLink(); return;
  }
  if (!waiting && now-sentAt>=80) {
    rangeCm=sense();
    if (rangeCm<=32 || rangeCm>400) halt();
    sentAt=millis(); waiting=true;
    client.printf("%lu %d\n",++seq,rangeCm);
  }
  if (client.available()) {
    int incoming=client.read();
    if (incoming<0 || pos>=sizeof(buffer)-1 || !waiting) { dropLink(); return; }
    if (incoming!='\n') { buffer[pos++]=char(incoming); return; }
    buffer[pos]='\0';
    unsigned long id=0;
    char cmd='S', extra;
    if (sscanf(buffer,"%lu %c%c",&id,&cmd,&extra)!=2 || id!=seq ||
        millis()-sentAt>150 || !strchr("SFLR",cmd)) {
      dropLink(); return;
    }
    waiting=false; pos=0; lastGood=millis();
    drive(cmd);
  }
  delay(1);
}
