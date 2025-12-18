import torch
import torchaudio
import librosa
import yaml
# from nltk.tokenize import word_tokenize
import phonemizer
import time

torch.set_num_threads(4)

# Setup
device = "cuda"#'cuda' if torch.cuda.is_available() else 'cpu'
global_phonemizer = phonemizer.backend.EspeakBackend(language='vi', preserve_punctuation=True, with_stress=True)

# Load model (1 lần duy nhất)
config = yaml.safe_load(open("/u01/colombo/hungnt/hieuld/tts/StyleTTS2/Configs/config_ft.yml"))
from models import *
from utils import *
from text_utils import TextCleaner

textclenaer = TextCleaner()
text_aligner = load_ASR_models(config['ASR_path'], config['ASR_config'])
pitch_extractor = load_F0_models(config['F0_path'])
from Utils.PLBERT.util import load_plbert
plbert = load_plbert(config['PLBERT_dir'])

model = build_model(recursive_munch(config['model_params']), text_aligner, pitch_extractor, plbert)
params = torch.load("/u01/colombo/hungnt/hieuld/tts/StyleTTS2/Models/LJSpeech/ver5/epoch_2nd_00099.pth", map_location='cuda')['net']

# params = torch.load("/u01/colombo/hungnt/hieuld/tts/StyleTTS2-LibriTTS/Models/LibriTTS/epochs_2nd_00020_no_bert.pth", map_location='cuda')['net']
for key in model:
    state_dict = params[key]
    # remove "module." prefix nếu có
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[len("module."):]] = v
        else:
            new_state_dict[k] = v

    model[key].load_state_dict(new_state_dict, strict=True)
    model[key].eval().to(device)

# params = torch.load("/u01/colombo/hungnt/hieuld/tts/StyleTTS2-LibriTTS/Models/LibriTTS/epochs_2nd_00020.pth",
#                     map_location='cuda')['net']
#
# for key in model:
#     state_dict = params[key]
#     new_state_dict = {}
#     for k, v in state_dict.items():
#         if k.startswith("module."):
#             new_state_dict[k[len("module."):]] = v
#         else:
#             new_state_dict[k] = v
#
#     model[key].load_state_dict(new_state_dict, strict=True)
#     model[key].eval().to(device)



from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule
sampler = DiffusionSampler(model.diffusion.diffusion, sampler=ADPM2Sampler(),
                           sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0), clamp=False)

# Hàm clone voice
def clone_voice(text, reference_audio_path):
    # Extract style từ reference
    wave, sr = librosa.load(reference_audio_path, sr=24000)
    audio, _ = librosa.effects.trim(wave, top_db=30)

    to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
    mel = to_mel(torch.from_numpy(audio).float())
    mel = (torch.log(1e-5 + mel.unsqueeze(0)) - (-4)) / 4
    mel = mel.to(device)

    with torch.no_grad():
        ref_s = model.style_encoder(mel.unsqueeze(1))
        ref_p = model.predictor_encoder(mel.unsqueeze(1))
        ref_style = torch.cat([ref_s, ref_p], dim=1)

    # Synthesize
    ps = global_phonemizer.phonemize([text.strip()])[0]
    # ps = ps.replace("t̪", "vhv.vn").replace("t", "tʰ").replace("vhv.vn", "t")
    # ps = ' '.join(word_tokenize(ps[0]))
    tokens = torch.LongTensor(textclenaer(ps)).to(device).unsqueeze(0)
    tokens = torch.cat([torch.LongTensor([0]).to(device).unsqueeze(0), tokens], dim=-1)

    input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
    text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(input_lengths.shape[0], -1).type_as(input_lengths)
    text_mask = torch.gt(text_mask+1, input_lengths.unsqueeze(1)).to(device)

    with torch.no_grad():
        t_en = model.text_encoder(tokens, input_lengths, text_mask)
        bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)

        s_pred = sampler(noise=torch.randn((1, 256)).unsqueeze(1).to(device),
                        embedding=bert_dur, features=ref_style, num_steps=5).squeeze(1)

        s = 0.7 * s_pred[:, 128:] + 0.3 * ref_style[:, 128:]
        ref = 0.3 * s_pred[:, :128] + 0.7 * ref_style[:, :128]

        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = model.predictor.lstm(d)
        duration = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1)
        pred_dur = torch.round(duration.squeeze()).clamp(min=1)

        pred_aln_trg = torch.zeros(input_lengths, int(pred_dur.sum().data))
        c_frame = 0
        for i in range(pred_aln_trg.size(0)):
            pred_aln_trg[i, c_frame:c_frame + int(pred_dur[i].data)] = 1
            c_frame += int(pred_dur[i].data)

        en = (d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0).to(device))
        F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
        asr = (t_en @ pred_aln_trg.unsqueeze(0).to(device))
        out = model.decoder(asr, F0_pred, N_pred, ref.squeeze().unsqueeze(0))

    return out.squeeze().cpu().numpy()[..., :-50]



# TEST
# import glob
# import soundfile as sf
# input_folder = "/home/general/TTS/train_model/audio"
# output_folder = "/home/general/TTS/train_model/audio_clone"
# os.makedirs(output_folder, exist_ok=True)
# text = "hello so now I want to tell you something about myself, do you know about my hometown, this is a beautiful place"

# wav_files = glob.glob(os.path.join(input_folder, "*.wav"))


# for wav_path in wav_files:
#     name = os.path.splitext(os.path.basename(wav_path))[0]
#     out_path = os.path.join(output_folder, name + "_clone.wav")

#     print(f"Cloning: {name}")
#     st = time.time()
#     wav = clone_voice(text, wav_path)
#     sf.write(out_path, wav, 24000)
#     print(f"Saved: {out_path} | time={time.time() - st:.2f}s")

# list_texts = ["Vietnam – Philippines: Unraveling the phenomenon in the SEA Games 33 semi-finals against Thailand.","Vietnam – Philippines: Unraveling the phenomenon in the SEA Games 33 semi-finals against Thailand. Vietnams next obstacle on its journey to the SEA Games 33 final is the Philippines, a major surprise at the tournament, reaching the semi-finals for the first time in 34 years. * Vietnam – Philippines: 3:30 PM, Monday, December 15th, on VnExpress. The last time the Philippines reached the SEA Games semi-finals was in 1991 on home soil. That was a time when a win only counted for two points; the Philippines drew with Vietnam 2-2, won against Malaysia 1-0, and lost to Indonesia 1-2 to advance as runners-up in their group. But in the semi-finals, they dropped their mask, suffering a crushing 2-6 defeat against Thailand, and then losing 0-2 to Singapore in the bronze medal match. 34 years later, the Philippines are once again enjoying the atmosphere of a SEA Games semi-final. Yesterday, their girls also overcame host Thailand after a penalty shootout, reaching the womens football final for the first time and facing Vietnam again. Philippine football is truly thriving at this SEA Games and they are dreaming of reaching both finals. Nguyen Dinh Bac celebrates the equalizer goal in the 2-1 victory against the Philippines in the semi-final of the 2025 Southeast Asian U23 Championship, at Gelora Bung Karno Stadium in Jakarta, Indonesia on July 25, 2025. Photo: Hai Tu. The Philippines were in a tough Group C, but they defeated Myanmar 2-0 and then the defending champions Indonesia 1-0. Coach Garrath McPherson affirmed that this was not a matter of luck or chance. His players showed enthusiasm and confidence, along with disciplined play, a willingness to hold onto the ball, and a readiness to compete physically. We wont change our approach. This is an opportunity for the young players to show themselves against a strong opponent, McPherson said at the press conference on the afternoon of December 14th. Vietnam is physically strong. We are too, and we mustnt let their midfielders and defenders have free rein with the ball."]
list_texts = ["xin chào việt nam, tôi rất vui được gặp bạn"]
for text in list_texts:
    st = time.time()
    # wav = clone_voice(text, "/home/general/TTS/train_model/audio/donal_trump.wav")
    sens = text.split('.')
    wavs = []
    for sen in sens:
        if sen:
            wav = clone_voice(sen, "/home/general/TTS/sangnq.wav")
            wavs.append(wav)

    all_wav = np.concatenate(wavs)
    print('Time cloning voice = ', time.time()-st)

    # Save hoặc play
    import soundfile as sf
    sf.write('/u01/colombo/hungnt/hieuld/tts/StyleTTS2/output_sangnq_full_2.wav', all_wav, 24000)

# import torch
# import torchaudio
# import librosa
# import yaml
# import phonemizer
# import time
# import numpy as np
#
# torch.set_num_threads(4)
#
# # Setup
# device = "cuda"
# global_phonemizer = phonemizer.backend.EspeakBackend(language='en-us', preserve_punctuation=True, with_stress=True)
#
# # Load model
# config = yaml.safe_load(open("/u01/colombo/hungnt/hieuld/tts/StyleTTS2/Configs/config_libritts.yml"))
# from models import *
# from utils import *
# from text_utils import TextCleaner
#
# textclenaer = TextCleaner()
# text_aligner = load_ASR_models(config['ASR_path'], config['ASR_config'])
# pitch_extractor = load_F0_models(config['F0_path'])
#
# # ❌ KHÔNG LOAD BERT
# # from Utils.PLBERT.util import load_plbert
# # plbert = load_plbert(config['PLBERT_dir'])
# plbert = None
#
# model = build_model(recursive_munch(config['model_params']), text_aligner, pitch_extractor, plbert)
# params = torch.load("/u01/colombo/hungnt/hieuld/tts/StyleTTS2-LibriTTS/Models/LibriTTS/epochs_2nd_00020.pth",
#                     map_location='cuda')['net']
#
# # Chỉ load 4 components cần thiết cho inference
# components_to_load = ['text_encoder', 'predictor', 'decoder', 'style_encoder', 'predictor_encoder']
#
# for key in components_to_load:
#     if key in model and key in params:
#         state_dict = params[key]
#         new_state_dict = {}
#         for k, v in state_dict.items():
#             if k.startswith("module."):
#                 new_state_dict[k[len("module."):]] = v
#             else:
#                 new_state_dict[k] = v
#
#         try:
#             model[key].load_state_dict(new_state_dict, strict=True)
#             model[key].eval().to(device)
#             print(f"✅ Loaded: {key}")
#         except Exception as e:
#             print(f"⚠️ Lỗi khi load {key}: {e}")
#
#
# # ❌ KHÔNG DÙNG DIFFUSION SAMPLER
#
# # ============================================
# # HÀM INFERENCE - KHÔNG DÙNG BERT VÀ DIFFUSION
# # ============================================
# def clone_voice_no_bert_no_diffusion(text, reference_audio_path):
#     """Inference hoàn toàn không dùng BERT và Diffusion"""
#
#     # 1. Extract style từ reference
#     wave, sr = librosa.load(reference_audio_path, sr=24000)
#     audio, _ = librosa.effects.trim(wave, top_db=30)
#
#     to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
#     mel = to_mel(torch.from_numpy(audio).float())
#     mel = (torch.log(1e-5 + mel.unsqueeze(0)) - (-4)) / 4
#     mel = mel.to(device)
#
#     with torch.no_grad():
#         ref_s = model.style_encoder(mel.unsqueeze(1))
#         ref_p = model.predictor_encoder(mel.unsqueeze(1))
#         ref_style = torch.cat([ref_s, ref_p], dim=1)  # [batch, 256]
#
#     # 2. Tokenize text
#     ps = global_phonemizer.phonemize([text.strip()])[0]
#     tokens = torch.LongTensor(textclenaer(ps)).to(device).unsqueeze(0)
#     tokens = torch.cat([torch.LongTensor([0]).to(device).unsqueeze(0), tokens], dim=-1)
#
#     input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
#     text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(input_lengths.shape[0], -1).type_as(input_lengths)
#     text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1)).to(device)
#
#     with torch.no_grad():
#         # 3. Text encoding
#         t_en = model.text_encoder(tokens, input_lengths, text_mask)  # [batch, seq_len, 337]
#
#         # ❌ BỎ BERT VÀ DIFFUSION - dùng ref_style trực tiếp
#         # Không cần predict style bằng diffusion, dùng luôn reference style
#
#         # Split style cho predictor và decoder
#         s = ref_style[:, 128:]  # [batch, 128] - content style
#         ref = ref_style[:, :128]  # [batch, 128] - speaker style
#
#         # 4. Duration prediction - DÙNG TEXT_ENCODER thay vì BERT
#         # ⚠️ VẤN ĐỀ Ở ĐÂY: predictor.text_encoder expect dimension từ bert_encoder
#         # Cần transpose để match shape
#         d_en = t_en.transpose(-1, -2)  # [batch, seq_len, 337] -> [batch, 337, seq_len]
#
#         d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
#         x, _ = model.predictor.lstm(d)
#         duration = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1)
#         pred_dur = torch.round(duration.squeeze()).clamp(min=1)
#
#         # 5. Create alignment
#         pred_aln_trg = torch.zeros(input_lengths, int(pred_dur.sum().data))
#         c_frame = 0
#         for i in range(pred_aln_trg.size(0)):
#             pred_aln_trg[i, c_frame:c_frame + int(pred_dur[i].data)] = 1
#             c_frame += int(pred_dur[i].data)
#
#         # 6. F0 and N prediction
#         en = (d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0).to(device))
#         F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
#
#         # 7. Decoder
#         asr = (t_en @ pred_aln_trg.unsqueeze(0).to(device))
#         out = model.decoder(asr, F0_pred, N_pred, ref.squeeze().unsqueeze(0))
#
#     return out.squeeze().cpu().numpy()[..., :-50]
#
#
# # ============================================
# # TEST
# # ============================================
# list_texts = ["hello vietnam, so now I want to tell you something about my hometown"]
#
# for text in list_texts:
#     st = time.time()
#     sens = text.split('.')
#     wavs = []
#
#     for sen in sens:
#         if sen.strip():
#             print(f"Processing: {sen[:50]}...")
#             try:
#                 wav = clone_voice_no_bert_no_diffusion(sen, "/home/general/TTS/sangnq.wav")
#                 wavs.append(wav)
#                 print(f"✅ Generated {len(wav)} samples")
#             except Exception as e:
#                 print(f"❌ Error: {e}")
#                 import traceback
#
#                 traceback.print_exc()
#
#     if wavs:
#         all_wav = np.concatenate(wavs)
#         print(f'⏱️ Time = {time.time() - st:.2f}s')
#
#         # Save
#         import soundfile as sf
#
#         output_path = '/u01/colombo/hungnt/hieuld/tts/StyleTTS2/output_no_bert_no_diffusion.wav'
#         sf.write(output_path, all_wav, 24000)
#         print(f"💾 Saved: {output_path}")