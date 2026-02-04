import torch

# 1. 设置路径
input_path = 'ckpts/bevdet-occ-r50-4d-stereo-24e.pth'
output_path = 'ckpts/bevdet-occ-r50-4d-stereo-24e-fixed.pth'

print(f"Loading from {input_path}...")
ckpt = torch.load(input_path, map_location='cpu')
state_dict = ckpt['state_dict']
new_state_dict = {}

# 2. 遍历并修改 key
for k, v in state_dict.items():
    # 如果 key 以 final_conv 或 predicter 开头，给它加上 occ_head. 前缀
    if k.startswith('final_conv') or k.startswith('predicter') or k.startswith('loss_occ'):
        new_k = 'occ_head.' + k
        print(f"Renaming: {k} -> {new_k}")
        new_state_dict[new_k] = v
    else:
        new_state_dict[k] = v

# 3. 保存
ckpt['state_dict'] = new_state_dict
torch.save(ckpt, output_path)
print(f"Done! Saved to {output_path}")