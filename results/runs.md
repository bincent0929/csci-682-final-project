### Morphizer Model
```text
training stories: 160000
validation stories: 20000
test stories: 20000
Attempting to load pretrained model from Hub: Morphological-Segmentation/en/en.safetensors for language 'en'.
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
C:\Users\harsh\.cache\huggingface\hub\models--Morphological-Segmentation--en\snapshots\b022bed6769b22b98ccac25b362ec1f93f41f1a8\en.safetensors
Model for language 'en' loaded successfully.
device: cuda
vocabulary size: 11836
encoded training stories: 160000
encoded validation stories: 20000
step 1: train loss 9.6112, validation loss 7.3565
step 1000: train loss 1.7392, validation loss 1.7801
step 2000: train loss 1.5618, validation loss 1.5842
step 3000: train loss 1.4146, validation loss 1.4479
step 4000: train loss 1.3859, validation loss 1.4110
step 5000: train loss 1.3171, validation loss 1.3614
step 6000: train loss 1.2437, validation loss 1.3710
step 7000: train loss 1.2603, validation loss 1.2946
step 8000: train loss 1.2301, validation loss 1.3056
step 9000: train loss 1.2433, validation loss 1.2111
step 10000: train loss 1.1729, validation loss 1.2477
step 11000: train loss 1.1897, validation loss 1.2192
step 12000: train loss 1.2365, validation loss 1.1987
step 13000: train loss 1.1700, validation loss 1.2227
step 14000: train loss 1.2353, validation loss 1.1596
step 15000: train loss 1.2327, validation loss 1.2125
step 16000: train loss 1.1913, validation loss 1.2026
step 17000: train loss 1.2353, validation loss 1.2034
step 18000: train loss 1.2148, validation loss 1.1493
step 19000: train loss 1.2023, validation loss 1.1694
step 20000: train loss 1.1648, validation loss 1.1742
sample 1:
She really wanted to mix anything fun.
So she spent a lot of times mixing them up together.
She mixed 
sample 2:
Once upon a time, there was a little girl named Millie.
She had a favorite doll that her favorite color.
It was 
sample 3:
She came closer and began to cry.
Timmy was so sad because he did not want to leave his friends.
The 
sample 4:
He got on his bike and started to ride his bike.
Sammy rode the bike very fast and went on his bike.
He
sample 5:
He got her favorite toy, because he was holding her diary.
He sat down next to her and gave her a big 
```

### BPE Model
```text
PS C:\Users\harsh\Code\682\Final\src\final_project> uv run TrainBPE.py
training stories: 160000
validation stories: 20000
test stories: 20000
device: cuda
vocabulary size: 321
encoded training stories: 160000
encoded validation stories: 20000
step 1: train loss 5.8720, validation loss 5.3549
step 1000: train loss 1.8540, validation loss 1.8330
step 2000: train loss 1.6502, validation loss 1.6470
step 3000: train loss 1.4262, validation loss 1.5534
step 4000: train loss 1.4868, validation loss 1.4745
step 5000: train loss 1.3016, validation loss 1.4646
step 6000: train loss 1.4476, validation loss 1.3877
step 7000: train loss 1.4452, validation loss 1.3857
step 8000: train loss 1.3739, validation loss 1.3770
step 9000: train loss 1.3769, validation loss 1.3181
step 10000: train loss 1.3760, validation loss 1.3295
step 11000: train loss 1.3308, validation loss 1.3196
step 12000: train loss 1.3301, validation loss 1.3144
step 13000: train loss 1.2903, validation loss 1.3167
step 14000: train loss 1.2875, validation loss 1.2972
step 15000: train loss 1.2702, validation loss 1.2807
step 16000: train loss 1.3612, validation loss 1.2825
step 17000: train loss 1.2717, validation loss 1.2696
step 18000: train loss 1.3954, validation loss 1.2727
step 19000: train loss 1.2829, validation loss 1.2891
step 20000: train loss 1.2600, validation loss 1.2563
sample 1:
Once upon a time there was a little girl named Lily.
She loved watching around in the garden and playing.
One day, she went to the park to
sample 2:
Bobby was so excited that he asked the rock if he could run too.
The rock together, but they couldn't la
sample 3:
It shook his head.
"No, Ben, no!
This is my picture.
It's too hard for your
sample 4:
And you have to share and be patient.
Do you understand?"
The teacher agreed and said, "Yes, I will
sample 5:
He was so surprised.
He dodged very ignorant and went to eat his crystal crystal.
He was
```