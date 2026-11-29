# Credits

This policy's weights (`azarath-faisal/reality-check-brain-weights@54923665d55591bf85992928dab5a68afe5a2dcc`)
use perception work by team **botanical mews**, published at
[`Stanleyhoo1/rc-scripted`](https://huggingface.co/Stanleyhoo1/rc-scripted) on 28 Nov 2026:

- `domain_cls`, the real-vs-simulator image classifier, is their `domain.pt` (commit 28fbe259 and later),
  unchanged: all 244 tensors are bit-identical.
- `keypoint_net` is a fine-tune of their ConvNeXt-tiny + FPN keypoint network `perception/model.pt`
  (commit 976dad65, "ConvNeXt-v6"), which they trained on simulator renders they generated themselves.

We found this during the event, on 29 Nov 2026. The credit for these two files belongs to them; any ruling
on their use is the judges'.
