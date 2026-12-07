
from huggingface_hub import login, upload_folder


login()


upload_folder(
    folder_path="data/leetcode_blend",
    repo_id="shanecandoit/leetcode_blend",
    repo_type="dataset",
)
