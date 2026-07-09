# Test Audio

## synthetic/

8 首由 8_class 同音源单音拼接而成的连续乐曲，用于 `continuous_music` 模型验证。

| 文件 | 真实品牌 |
|---|---|
| `synthetic_pearlriver.wav` | PearlRiver |
| `synthetic_youngchang.wav` | YoungChang |
| `synthetic_steinway_t.wav` | Steinway-T |
| `synthetic_hsinghai.wav` | Hsinghai |
| `synthetic_kawai.wav` | Kawai |
| `synthetic_steinway.wav` | Steinway |
| `synthetic_kawai_g.wav` | Kawai-G |
| `synthetic_yamaha.wav` | Yamaha |

重新生成或运行 8/8 验证：

```bash
python scripts/validate_continuous_music.py
```

（需已下载 8_class 数据集到 `data/raw/hf_datasets_cache/`）
