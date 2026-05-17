import pandas as pd
import re
import json

def get_contract_signature(contract_name):
    year_pattern = re.compile(r'(\d{2})(?=-|$)')
    years = [int(m.group(1)) for m in year_pattern.finditer(contract_name)]
    
    if not years:
        return contract_name
        
    base_year = min(years)
    signature = contract_name
    
    for match in reversed(list(year_pattern.finditer(contract_name))):
        year_val = int(match.group(1))
        relative_offset = year_val - base_year
        start, end = match.span()
        signature = signature[:start] + f"{{Y{relative_offset}}}" + signature[end:]
        
    return signature

def build_lme_mapping(csv_path, output_json_path):
    print(f"正在读取数据源: {csv_path} ...")
    df = pd.read_csv(csv_path)
    
    # 存储最终的映射关系： { "旧合约" : "新合约" }
    final_mapping = {}
    
    # 按金属品种进行分组处理
    for metal in df['metal'].unique():
        # 获取 2025年 (新) 和 2022/23年 (旧) 的数据行
        new_row = df[(df['source'] == 'dataset/*.arrow') & (df['metal'] == metal)]
        old_row = df[(df['source'] == 'dataset_2/*.arrow') & (df['metal'] == metal)]
        
        # 确保该品种在两份数据集中都存在
        if new_row.empty or old_row.empty:
            continue
            
        # 提取合约字符串并拆分为列表
        new_contracts = [c.strip() for c in new_row['contracts'].iloc[0].split(',')]
        old_contracts = [c.strip() for c in old_row['contracts'].iloc[0].split(',')]
        
        # 核心逻辑1：为 2025 年的新数据建立 "逻辑签名 -> 真实新合约" 的反向查询字典
        sig_to_new = {get_contract_signature(c): c for c in new_contracts}
        
        # 核心逻辑2：遍历旧合约，转化为签名后，去字典里找有没有对应的新合约
        metal_match_count = 0
        for old_c in old_contracts:
            sig = get_contract_signature(old_c)
            # 如果旧合约的逻辑签名在 2025 年的字典中找到了
            if sig in sig_to_new:
                final_mapping[old_c] = sig_to_new[sig]
                metal_match_count += 1
                
        print(f"  - {metal}: 成功匹配 {metal_match_count} 个价差合约")
    
    # 将字典保存为 JSON 文件
    with open(output_json_path, 'w', encoding='utf-8') as f:
        # indent=4 让 JSON 文件有良好的可读性和缩进
        json.dump(final_mapping, f, indent=4, ensure_ascii=False)
        
    print(f"\n✅ 映射完成！共计提取了 {len(final_mapping)} 对核心价差合约。")
    print(f"📁 文件已保存至: {output_json_path}")


if __name__ == "__main__":
    # 输入的 CSV 文件名
    INPUT_CSV = "/rds/general/user/hq122/home/ArticLake_Covar/validation_assets.csv"
    # 输出的 JSON 映射文件名
    OUTPUT_JSON = "/rds/general/user/hq122/home/ArticLake_Covar/lme_contract_mapping.json"
    
    build_lme_mapping(INPUT_CSV, OUTPUT_JSON)