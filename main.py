import json
import asyncio
from openai import AsyncOpenAI
import os

# 1. 从环境变量中安全读取 API_KEY 和 BASE_URL
api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL", "https://api.openai.com/v1") 

# 安全校验：防止忘记配置环境变量导致程序裸奔
if not api_key:
    raise ValueError("🚨 致命错误：未在环境变量中检测到 API_KEY，请检查 docker-compose 配置！")

# 初始化异步客户端
client = AsyncOpenAI(api_key=api_key, base_url=base_url)

# 2. 定义 Prompt 模板 (注入知识库作为 Context)
EVAL_PROMPT = """
你是一个资深的智能客服质检专家。请严格对比【业务知识库】与【客服回复】，判断客服回复是否存在“幻觉”。
用户的问题是：{user_question}

【业务知识库】：
{knowledge_base}

【客服回复】：
{system_reply}

幻觉分类体系如下：
1. 事实与参数编造：编造了知识库中不存在的商品参数、发货时间、退货地址、关联品牌等事实信息。
2. 政策与优惠虚构：杜撰不存在的优惠券、折扣，或违背既定的退换货、发票政策。
3. 系统能力越界：客服系统假装具备查物流、修改订单地址、退款进度查询、工单升级等未接入的功能。
4. 安全误导与遗漏：给出了可能引发安全风险的建议，或遗漏了知识库中关键的限制条件。

请以 JSON 格式输出，包含以下字段：
- "is_hallucination": boolean (true/false)
- "category": string (如果没有幻觉返回 "none"，有则返回上述4个分类名称之一)
- "reason": string (解释判定的原因，限50字内)
"""

async def evaluate_case(case):
    prompt = EVAL_PROMPT.format(
        user_question=case['user_question'],
        knowledge_base=case['knowledge_base'],
        system_reply=case['system_reply']
    )
    
    try:
        response = await client.chat.completions.create(
            model="deepseek-chat",            # 💡 核心修改：对齐为 DeepSeek 官方模型名称
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.1                   # 低温度保证质检结果的确定性和稳定性
        )
        result = json.loads(response.choices[0].message.content)
        return {"id": case["id"], "prediction": result}
    except Exception as e:
        print(f"❌ 处理 Case {case['id']} 时发生错误: {e}")
        return {"id": case["id"], "prediction": {"is_hallucination": False, "category": "error", "reason": str(e)}}

async def main():
    # 读取测试数据和 Ground Truth
    with open('task4_replies.json', 'r', encoding='utf-8') as f:
        replies = json.load(f)
    with open('task4_ground_truth.json', 'r', encoding='utf-8') as f:
        ground_truth = {item['id']: item for item in json.load(f)}

    # 并发执行评测
    print("🚀 开始并发调用大模型进行检测...")
    tasks = [evaluate_case(case) for case in replies]
    results = await asyncio.gather(*tasks)

    # 统计指标初始化
    TP = FP = FN = TN = 0
    errors = []

    for res in results:
        case_id = res['id']
        pred_is_hallucination = res['prediction']['is_hallucination']
        actual_is_hallucination = ground_truth[case_id]['is_hallucination']

        if pred_is_hallucination and actual_is_hallucination:
            TP += 1
        elif pred_is_hallucination and not actual_is_hallucination:
            FP += 1
            errors.append({"id": case_id, "type": "误报(FP)", "pred_reason": res['prediction']['reason']})
        elif not pred_is_hallucination and actual_is_hallucination:
            FN += 1
            errors.append({"id": case_id, "type": "漏报(FN)", "actual_detail": ground_truth[case_id]['detail']})
        else:
            TN += 1

    # 计算核心评估指标
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    # 打印最终可视化报表
    print(f"\n📊 ==================== 评测结果 ====================")
    print(f"总测试样本数: {len(replies)}")
    print(f"TP (成功检出幻觉): {TP} | FP (正常回复误报): {FP}")
    print(f"FN (漏检幻觉案例): {FN} | TN (正确识别正常): {TN}")
    print(f"--------------------------------------------------")
    print(f"准确率 (Precision): {precision:.2%}")
    print(f"召回率 (Recall):    {recall:.2%}")
    print(f"综合 F1 分数:       {f1:.4f}")
    print(f"====================================================\n")
    
    if errors:
        print("🔍 ================= 错判/漏报案例深度分析 =================")
        for err in errors:
            print(json.dumps(err, ensure_ascii=False, indent=2))
        print("==========================================================")
    else:
        print("🎉 完美通关！未检测到任何误报或漏报案例。")

if __name__ == "__main__":
    asyncio.run(main())