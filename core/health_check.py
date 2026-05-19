import requests
import time
import sys
import os
import socket

def get_host_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    finally:
        s.close()
    return ip

def health_check(address=None, port=None, timeout=6000, interval=10):
    """
    持续检查服务健康状态直到部署完成
    """
    address = get_host_ip()
    port = 8000
    url = f"http://{address}:{port}/health"
    
    print(f"开始检查服务健康状态...")
    print(f"目标地址: {url}")
    start_time = time.time()
    
    while True:
        elapsed = time.time() - start_time
        if elapsed > timeout:
            print(f"健康检查超时（{timeout}秒），服务未能启动")
            return True
        
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                print(f"✓ 服务启动成功！耗时: {elapsed:.2f}秒")
                print(f"健康检查响应: {response.text}")
                break
        except requests.exceptions.RequestException as e:
            time.sleep(interval)
    
    # 等待10秒
    print("等待10秒以确保服务完全就绪...")
    time.sleep(10)
    print("服务已完全就绪，可以开始使用")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--address", type=str, help="服务地址")
    parser.add_argument("--port", type=str, help="服务端口")
    args = parser.parse_args()
    
    health_check(address=args.address, port=args.port)
