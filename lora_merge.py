#1.模型合并
from peft import AutoPeftModelForCausalLM

path_to_adapter="output_qwen/checkpoint-7000"

new_model_directory="llm_model/qwen_1.8b_chat_law_qa_newdata"

model = AutoPeftModelForCausalLM.from_pretrained(
    path_to_adapter, # path to the output directory
    device_map="auto",
    trust_remote_code=True

).eval()



merged_model = model.merge_and_unload()

# max_shard_size and safe serialization are not necessary.

# They respectively work for sharding checkpoint and save the model to safetensors

merged_model.save_pretrained(new_model_directory, max_shard_size="2048MB", safe_serialization=True) 

#2.分词器保存
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    path_to_adapter,
    trust_remote_code = True
)

tokenizer.save_pretrained(new_model_directory)