#include "commandgener.hpp"
 
#include "tools/math_tools.hpp"
 
namespace auto_aim
{
namespace multithread
{
 
CommandGener::CommandGener(
  auto_aim::Shooter & shooter, auto_aim::Aimer & aimer, io::UsbSerial & usb_serial,  // [CHANGED]
  tools::Plotter & plotter, bool debug)
: shooter_(shooter),
  aimer_(aimer),
  usb_serial_(usb_serial),   // [CHANGED]
  plotter_(plotter),
  stop_(false),
  debug_(debug)
{
  thread_ = std::thread(&CommandGener::generate_command, this);
}
 
CommandGener::~CommandGener()
{
  {
    std::lock_guard<std::mutex> lock(mtx_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}
 
void CommandGener::push(
  const std::list<auto_aim::Target> & targets, const std::chrono::steady_clock::time_point & t,
  double bullet_speed, const Eigen::Vector3d & gimbal_pos)
{
  std::lock_guard<std::mutex> lock(mtx_);
  latest_ = {targets, t, bullet_speed, gimbal_pos};
  cv_.notify_one();
}
 
void CommandGener::generate_command()
{
  auto t0 = std::chrono::steady_clock::now();
  while (!stop_) {
    std::optional<Input> input;
    {
      std::lock_guard<std::mutex> lock(mtx_);
      if (latest_ && tools::delta_time(std::chrono::steady_clock::now(), latest_->t) < 0.2) {
        input = latest_;
      } else
        input = std::nullopt;
    }
    if (input) {
      auto command = aimer_.aim(input->targets_, input->t, input->bullet_speed);
      command.shoot = shooter_.shoot(command, aimer_, input->targets_, input->gimbal_pos);
      command.horizon_distance = input->targets_.empty()
                                   ? 0
                                   : std::sqrt(
                                       tools::square(input->targets_.front().ekf_x()[0]) +
                                       tools::square(input->targets_.front().ekf_x()[2]));
 
      // [CHANGED] 将 io::Command 转换为 io::Dataframe 后通过 usb_serial 发送
      io::Dataframe tx;
      // Dataframe 和协议线上均使用弧度，UsbSerial 只负责方向修正。
      tx.yaw = static_cast<float>(command.yaw);
      tx.pitch = static_cast<float>(command.pitch);
      usb_serial_.send(tx);
 
      if (debug_) {
        nlohmann::json data;
        data["t"] = tools::delta_time(std::chrono::steady_clock::now(), t0);
        data["cmd_yaw"] = command.yaw * 57.3;
        data["cmd_pitch"] = command.pitch * 57.3;
        data["shoot"] = command.shoot;
        data["horizon_distance"] = command.horizon_distance;
        plotter_.plot(data);
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));  //approximately 500Hz
  }
}
}  // namespace multithread

}  // namespace auto_aim
