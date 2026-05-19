#!/usr/bin/env python3
import argparse
import asyncio
import time
import json
from openai import AsyncOpenAI
import statistics
from urllib.parse import quote


async def single_video_request(client, video_paths, audio_paths, prompt, fps, max_tokens, temperature, model, request_id, original_item=None, top_k=1, top_p=1.0, repetition_penalty=1.05):
    """单次视频推理请求"""
    start_time = time.time()
    try:
        # 构建消息内容
        content = []
        
        # 添加所有视频（对路径进行 URL 编码，处理 # 等特殊字符）
        for video_path in video_paths:
            # URL 编码路径，但保留斜杠
            encoded_path = quote(video_path, safe='/:')
            content.append({
                "type": "video_url",
                "video_url": {"url": f"file://{encoded_path}"},
                "fps": fps
            })
        
        # 添加所有音频（如果提供）
        for audio_path in audio_paths:
            # URL 编码路径，但保留斜杠
            encoded_path = quote(audio_path, safe='/:')
            content.append({
                "type": "audio_url",
                "audio_url": {"url": f"file://{encoded_path}"},
            })
        
        # 添加文本提示词
        content.append({
            "type": "text",
            "text": prompt
        })
        
        messages = [{
            "role": "user",
            "content": content
        }]

        # 构建 extra_body，传入非标准参数
        extra_body = {
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
        }

        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,  # 标准参数，直接传入
            extra_body=extra_body  # 非标准参数，通过 extra_body 传入
        )
        
        elapsed = time.time() - start_time
        tokens = response.usage.total_tokens
        generated_text = response.choices[0].message.content
        
        return {
            "success": True,
            "request_id": request_id,
            "elapsed": elapsed,
            "tokens": tokens,
            "throughput": tokens / elapsed if elapsed > 0 else 0,
            "video_paths": video_paths,
            "audio_paths": audio_paths,
            "prompt": prompt,
            "generated_text": generated_text,
            "original_item": original_item
        }
    except Exception as e:
        elapsed = time.time() - start_time
        return {
            "success": False,
            "request_id": request_id,
            "elapsed": elapsed,
            "error": str(e),
            "video_paths": video_paths,
            "audio_paths": audio_paths,
            "prompt": prompt,
            "original_item": original_item
        }


def load_jsonl(file_path):
    """加载 jsonl 文件，支持路径中包含特殊字符（如#）"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    item = json.loads(line)
                    data.append(item)
                except json.JSONDecodeError as e:
                    print(f"⚠️  警告: 第 {line_num} 行 JSON 解析失败: {e}")
                    print(f"   行内容前100字符: {line[:100]}")
                    continue
    return data


async def run_video_benchmark(args):
    """运行视频压力测试"""
    client = AsyncOpenAI(
        base_url=f"http://{args.host}:{args.port}/v1",
        api_key="EMPTY",
        timeout=args.timeout
    )

    # 如果提供了 jsonl 文件，则从文件读取数据
    if args.data_file:
        print(f"从 jsonl 文件加载数据: {args.data_file}")
        data_items = load_jsonl(args.data_file)
        print(f"加载了 {len(data_items)} 条数据")
        
        print(f"====== 批量视频推理 ======")
        print(f"服务地址: {args.host}:{args.port}")
        print(f"数据文件: {args.data_file}")
        print(f"样本数量: {len(data_items)}")
        print(f"并发数: {args.concurrency}")
        print(f"FPS: {args.fps}")
        print(f"最大tokens: {args.max_tokens}")
        print(f"========================\n")
        
        # 准备请求任务 - 直接按样本数处理
        tasks = []
        for i, item in enumerate(data_items):
            # 处理 video_path：与 new-data 一致，优先 videos 再 video_path
            video_path_raw = item.get("videos") or item.get("video_path") or []
            if isinstance(video_path_raw, str):
                video_paths = [video_path_raw]
            elif isinstance(video_path_raw, list) and video_path_raw:
                video_paths = [p for p in video_path_raw if isinstance(p, str)]
            else:
                video_paths = []
            
            # 处理 audios：应该是列表
            audio_paths = item.get("audios", [])
            if not isinstance(audio_paths, list):
                audio_paths = [audio_paths] if audio_paths else []
            
            prompt = item.get("query", args.prompt)
            
            task = single_video_request(
                client,
                video_paths,
                audio_paths,
                prompt,
                args.fps,
                args.max_tokens,
                args.temperature,
                args.model,
                i,
                item,
                args.top_k,
                args.top_p,
                args.repetition_penalty
            )
            tasks.append(task)
    else:
        print(f"====== 视频推理 (单文件模式) ======")
        print(f"服务地址: {args.host}:{args.port}")
        print(f"视频路径: {args.video_path}")
        if args.audio_path:
            print(f"音频路径: {args.audio_path}")
        print(f"提示词: {args.prompt}")
        print(f"FPS: {args.fps}")
        print(f"最大tokens: {args.max_tokens}")
        print(f"========================\n")
        
        # 单文件模式：只处理一次
        tasks = [
            single_video_request(
                client,
                [args.video_path],
                [args.audio_path] if args.audio_path else [],
                args.prompt,
                args.fps,
                args.max_tokens,
                args.temperature,
                args.model,
                0,
                None,
                args.top_k,
                args.top_p,
                args.repetition_penalty
            )
        ]
    
    # 分批并发执行
    results = []
    start_time = time.time()
    total_tasks = len(tasks)
    
    for i in range(0, len(tasks), args.concurrency):
        batch = tasks[i:i + args.concurrency]
        batch_results = await asyncio.gather(*batch)
        results.extend(batch_results)
        print(f"完成: {len(results)}/{total_tasks}", flush=True)
    
    total_time = time.time() - start_time

    # 统计结果
    success_results = [r for r in results if r["success"]]
    failed_results = [r for r in results if not r["success"]]
    
    print(f"\n====== 推理结果 ======")
    print(f"总样本数: {len(results)}")
    print(f"成功: {len(success_results)}")
    print(f"失败: {len(failed_results)}")
    print(f"总耗时: {total_time:.2f}秒")
    print(f"平均QPS: {len(results) / total_time:.2f}")
    
    if success_results:
        latencies = [r["elapsed"] for r in success_results]
        throughputs = [r["throughput"] for r in success_results]
        total_tokens = sum(r["tokens"] for r in success_results)
        
        print(f"\n---- 延迟统计 ----")
        print(f"平均延迟: {statistics.mean(latencies):.3f}秒")
        print(f"中位延迟: {statistics.median(latencies):.3f}秒")
        print(f"最小延迟: {min(latencies):.3f}秒")
        print(f"最大延迟: {max(latencies):.3f}秒")
        if len(latencies) > 1:
            print(f"标准差: {statistics.stdev(latencies):.3f}秒")
        
        print(f"\n---- 吞吐量统计 ----")
        print(f"总tokens: {total_tokens}")
        print(f"平均吞吐: {statistics.mean(throughputs):.2f} tokens/s")
        print(f"总体吞吐: {total_tokens / total_time:.2f} tokens/s")
    
    if failed_results:
        print(f"\n---- 失败请求 ----")
        for r in failed_results[:5]:  # 只显示前5个
            print(f"Request {r['request_id']}: {r['error']}")
        if len(failed_results) > 5:
            print(f"... 还有 {len(failed_results) - 5} 个失败请求")
    
    print("========================")
    
    # 保存详细结果到 jsonl 文件
    if args.output_file:
        print(f"\n保存详细结果到: {args.output_file}")
        with open(args.output_file, 'w', encoding='utf-8') as f:
            for result in results:
                # 提取 video_path（列表的第一个元素，如果存在）
                video_path = result["video_paths"][0] if result["video_paths"] else None
                
                if result["success"]:
                    # 构建输出项：video_path + videos，便于评测脚本按路径匹配（与 MTD/Gemini3 转换格式一致）
                    output_item = {
                        "video_path": video_path,
                        "videos": [video_path] if video_path else [],
                    }
                    output_item["inference_result"] = result["generated_text"]
                    output_item["annotation"] = result["generated_text"]
                    output_item["tokens_used"] = result["tokens"]
                    output_item["inference_time"] = result["elapsed"]
                    output_item["request_id"] = result["request_id"]
                    
                    f.write(json.dumps(output_item, ensure_ascii=False) + "\n")
                else:
                    # 失败的请求也保存
                    output_item = {
                        "video_path": video_path,
                        "videos": [video_path] if video_path else [],
                    }
                    output_item["inference_error"] = result["error"]
                    output_item["inference_time"] = result["elapsed"]
                    output_item["request_id"] = result["request_id"]
                    
                    f.write(json.dumps(output_item, ensure_ascii=False) + "\n")
        
        print(f"✓ 成功保存 {len(results)} 条结果到 {args.output_file}")


def main():
    parser = argparse.ArgumentParser(description="批量视频推理")
    parser.add_argument("--host", type=str, default="localhost", help="vLLM服务地址")
    parser.add_argument("--port", type=int, default=8000, help="vLLM服务端口")
    parser.add_argument("--concurrency", type=int, default=10, help="并发数")
    
    # 支持两种模式：单文件模式或 jsonl 文件模式
    parser.add_argument("--data-file", type=str, default=None, help="jsonl 数据文件路径（如果提供，则从文件读取视频和音频）")
    parser.add_argument("--video-path", type=str, default=None, help="视频文件路径（单文件模式）")
    parser.add_argument("--audio-path", type=str, default=None, help="音频文件路径（可选，单文件模式）")
    parser.add_argument("--prompt", type=str, default="描述这个视频", help="测试提示词（单文件模式）")
    
    parser.add_argument("--fps", type=int, default=1, help="视频采样帧率")
    parser.add_argument("--max-tokens", type=int, default=4096, help="最大生成token数")
    parser.add_argument("--temperature", type=float, default=0.0, help="采样温度")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-P 采样参数（nucleus sampling）")
    parser.add_argument("--top-k", type=int, default=1, help="Top-K 采样参数")
    parser.add_argument("--repetition-penalty", type=float, default=1.05, help="重复惩罚系数")
    parser.add_argument("--timeout", type=float, default=600.0, help="请求超时时间(秒)")
    parser.add_argument("--model", type=str, default="/inspire/ssd/project/video-generation/public/zhuying/Qwen3-Omni-30B-A3B-Instruct", help="模型路径")
    parser.add_argument("--output-file", type=str, default=None, help="保存详细结果的 jsonl 文件路径")
    args = parser.parse_args()
    
    # 验证参数
    if not args.data_file and not args.video_path:
        parser.error("必须提供 --data-file 或 --video-path 之一")

    asyncio.run(run_video_benchmark(args))


if __name__ == "__main__":
    main()
