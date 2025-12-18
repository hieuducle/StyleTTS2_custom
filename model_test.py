# import torch
#
# path = "/u01/colombo/hungnt/hieuld/tts/StyleTTS2-LibriTTS/Models/LibriTTS/epochs_2nd_00020.pth"   # đổi thành đường dẫn file của bạn
#
# ckpt = torch.load(path, map_location="cpu")
#
# print("=== Top-level keys in checkpoint ===")
# for k in ckpt['net'].keys():
#     print("-", k)

import torch

# Load checkpoint
path = "/u01/colombo/hungnt/hieuld/tts/StyleTTS2-LibriTTS/Models/LibriTTS/epochs_2nd_00020.pth"
ckpt = torch.load(path, map_location="cpu")

print("=== Keys trước khi xóa ===")
print(list(ckpt['net'].keys()))

# Xóa 2 layer
if 'bert' in ckpt['net']:
    del ckpt['net']['bert']
    print("✓ Xóa: bert")

if 'bert_encoder' in ckpt['net']:
    del ckpt['net']['bert_encoder']
    print("✓ Xóa: bert_encoder")

print("\n=== Keys sau khi xóa ===")
print(list(ckpt['net'].keys()))

# Save checkpoint mới
new_path = "/u01/colombo/hungnt/hieuld/tts/StyleTTS2-LibriTTS/Models/LibriTTS/epochs_2nd_00020_no_bert.pth"
torch.save(ckpt, new_path)
print(f"\n✓ Lưu checkpoint mới: {new_path}")