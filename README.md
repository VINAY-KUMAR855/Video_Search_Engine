# Video Search Engine

This is first version. In this version we only considered image and text. 
I used openai/clip-vit-base-patch32.

# Sample outputs

(venv) sureshsecond@majji-vinay-kumar:~/End_to_end_projects_1/Video_Search_Engine$ python3 search_images.py index --folder ./images \
Loading weights: 100%|█████████████████████████████████████████████████████████████| 398/398 [00:00<00:00, 7605.65it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Saved 19 images embeddings in image_index.npz

(venv) sureshsecond@majji-vinay-kumar:~/End_to_end_projects_1/Video_Search_Engine$ python3 search_images.py search --query "flowers" \
Loading weights: 100%|█████████████████████████████████████████████████████████████| 398/398 [00:00<00:00, 8446.84it/s]

Query: 'flowers'
1. score = 0.250  ->   ./images/dog_with_flower.jpeg
2. score = 0.243  ->   ./images/sunflower_glasses.jpeg
3. score = 0.227  ->   ./images/butterfly_flower.jpeg
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

(venv) sureshsecond@majji-vinay-kumar:~/End_to_end_projects_1/Video_Search_Engine$ python3 search_images.py search --query "school bag" \
Loading weights: 100%|████████████████████████████████████████████████████████████| 398/398 [00:00<00:00, 10028.55it/s]

Query: 'school bag'
1. score = 0.304  ->   ./images/Untitled.jpeg
2. score = 0.223  ->   ./images/cat_wearing_scarf.jpeg
3. score = 0.214  ->   ./images/cat_waering_collar.jpeg
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

Note: I saved images images with some captions, but i didn't passes these names or tages. i only passed images.