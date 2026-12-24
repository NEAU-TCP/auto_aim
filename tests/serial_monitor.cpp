#include <chrono>
#include <csignal>
#include <cstdio>
#include <iostream>
#include <thread>
#include "serial/serial.h"

namespace { volatile sig_atomic_t g_running = 1; void sigint_handler(int) { g_running = 0; } }
typedef union { uint8_t i8[4]; float f32; int32_t i32; } F32ToI32;

int main(int argc, char *argv[]) {
  signal(SIGINT, sigint_handler);
  std::string port = "/dev/ttyACM0";
  float yaw_target = 0.3f;  // 和 yaw_serial_test 默认一致
  if (argc > 1) port = argv[1];
  if (argc > 2) yaw_target = std::stof(argv[2]);

  serial::Serial ser;
  ser.setPort(port); ser.setBaudrate(921600);
  auto to = serial::Timeout::simpleTimeout(5);
  ser.setTimeout(to);
  try { ser.open(); } catch (...) { std::cerr<<"open err"<<std::endl; return 1; }
  std::cout << "[INFO] "<<port<<" yaw="<<yaw_target<<" rad 间隔1ms" << std::endl;

  unsigned long tx = 0, rx = 0;
  auto t0 = std::chrono::steady_clock::now(), lt = t0;

  while (g_running) {
    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - lt).count() >= 1) {
      lt = now;
      // 和 usbserial.cpp send() 完全一致
      F32ToI32 f[5];
      f[0].f32 = 0; f[1].f32 = 0;
      f[2].f32 = static_cast<float>(yaw_target * 20.0f);
      f[3].f32 = 0;
      f[4].i32 = 0;
      uint8_t buf[22]={0}; buf[0]=0xFA; buf[21]=(1<<2);
      for(int i=0;i<5;i++) for(int j=0;j<4;j++) buf[i*4+j+1]=f[i].i8[j];
      try{ser.write(buf,22); tx++;}
      catch(...){break;}
    }

    // 接收
    uint8_t b=0;
    try{ser.read(&b,1);}catch(...){continue;}
    if(b!=0xFA) continue;
    uint8_t rb[23]; rb[0]=0xFA;
    try{if(ser.read(rb+1,22)<22) continue;}catch(...){continue;}
    rx++;

    uint8_t fl=rb[21];
    F32ToI32 fr[5];
    for(int i=0;i<5;i++) for(int j=0;j<4;j++) fr[i].i8[j]=rb[i*4+j+1];

    double t=std::chrono::duration<double>(now-t0).count();
    printf("#%lu [%.1fs] TX=%lu pitch=%.2f yaw=%.2f time=%d fl=0x%02X tail=0x%02X\n",
           rx,t,tx,fr[2].f32,fr[3].f32,fr[4].i32,fl,rb[22]);
  }

  uint8_t stop[22]={0}; stop[0]=0xFA; stop[21]=(1<<2);
  for(int i=0;i<5;i++){try{ser.write(stop,22);}catch(...){} std::this_thread::sleep_for(std::chrono::milliseconds(20));}
  ser.close();
  std::cout<<"[INFO] TX="<<tx<<" RX="<<rx<<std::endl;
  return 0;
}
