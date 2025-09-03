# Copyright (c) Alibaba Cloud.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A simple web interactive chat demo based on gradio."""
import os
from argparse import ArgumentParser
import base64
import gradio as gr
import mdtex2html

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation import GenerationConfig


DEFAULT_CKPT_PATH = 'Qwen/Qwen-7B-Chat'


def _get_args():
    parser = ArgumentParser()
    parser.add_argument("-c", "--checkpoint-path", type=str, default=DEFAULT_CKPT_PATH,
                        help="Checkpoint name or path, default to %(default)r")
    parser.add_argument("--cpu-only", action="store_true", help="Run demo with CPU only")

    parser.add_argument("--share", action="store_true", default=False,
                        help="Create a publicly shareable link for the interface.")
    parser.add_argument("--inbrowser", action="store_true", default=False,
                        help="Automatically launch the interface in a new tab on the default browser.")
    parser.add_argument("--server-port", type=int, default=8000,
                        help="Demo server port.")
    parser.add_argument("--server-name", type=str, default="127.0.0.1",
                        help="Demo server name.")

    args = parser.parse_args()
    return args


def _load_model_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint_path, trust_remote_code=True, resume_download=True,
    )

    if args.cpu_only:
        device_map = "cpu"
    else:
        device_map = "auto"

    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_path,
        device_map=device_map,
        trust_remote_code=True,
        resume_download=True,
    ).eval()

    config = GenerationConfig.from_pretrained(
        args.checkpoint_path, trust_remote_code=True, resume_download=True,
    )

    return model, tokenizer, config


def postprocess(self, y):
    if y is None:
        return []
    for i, (message, response) in enumerate(y):
        y[i] = (
            None if message is None else mdtex2html.convert(message),
            None if response is None else mdtex2html.convert(response),
        )
    return y


gr.Chatbot.postprocess = postprocess


def _parse_text(text):
    lines = text.split("\n")
    lines = [line for line in lines if line != ""]
    count = 0
    for i, line in enumerate(lines):
        if "```" in line:
            count += 1
            items = line.split("`")
            if count % 2 == 1:
                lines[i] = f'<pre><code class="language-{items[-1]}">'
            else:
                lines[i] = f"<br></code></pre>"
        else:
            if i > 0:
                if count % 2 == 1:
                    line = line.replace("`", r"\`")
                    line = line.replace("<", "&lt;")
                    line = line.replace(">", "&gt;")
                    line = line.replace(" ", "&nbsp;")
                    line = line.replace("*", "&ast;")
                    line = line.replace("_", "&lowbar;")
                    line = line.replace("-", "&#45;")
                    line = line.replace(".", "&#46;")
                    line = line.replace("!", "&#33;")
                    line = line.replace("(", "&#40;")
                    line = line.replace(")", "&#41;")
                    line = line.replace("$", "&#36;")
                lines[i] = "<br>" + line
    text = "".join(lines)
    return text


def _gc():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()



def _launch_demo(args, model, tokenizer, config):

    def predict(_query, _chatbot, _task_history):
        print(f"User: {_parse_text(_query)}")
        _chatbot.append((_parse_text(_query), ""))
        full_response = ""

        for response in model.chat_stream(tokenizer, _query, history=_task_history, generation_config=config):
            _chatbot[-1] = (_parse_text(_query), _parse_text(response))

            yield _chatbot
            full_response = _parse_text(response)

        print(f"History: {_task_history}")
        _task_history.append((_query, full_response))
        print(f"Qwen-Chat: {_parse_text(full_response)}")

    def regenerate(_chatbot, _task_history):
        if not _task_history:
            yield _chatbot
            return
        item = _task_history.pop(-1)
        _chatbot.pop(-1)
        yield from predict(item[0], _chatbot, _task_history)

    def reset_user_input():
        return gr.update(value="")

    def reset_state(_chatbot, _task_history):
        _task_history.clear()
        _chatbot.clear()
        _gc()
        return _chatbot
    # 转换路径为系统标准格式
    bg_image_path = os.path.normpath(r"D:\dgl\Qwen-main\Qwen-main\background.jpg")

# 将本地图片转为 Base64
    def image_to_base64(path):
        with open(path, "rb") as f:
            return "data:image/jpg;base64," + base64.b64encode(f.read()).decode()

    bg_base64 = image_to_base64(bg_image_path)

    custom_css = f"""
html, body, .gradio-container {{
    height: 100vh !important;
    margin: 0 !important;
    padding: 0 !important;
}}
.gradio-container {{
    background: url('{bg_base64}') no-repeat center center fixed !important;
    background-size: cover !important;
}}


"""

    with gr.Blocks(css=custom_css) as demo:
        gr.Markdown("""\
<p align="center"><img src="/gradio_api/file=./newlogo.jpg" style="height: 120px"/><p>""")
        gr.Markdown("""<b><center><font size=6>你好，我是律鉴先知</center></b>""")
     #   gr.Markdown("""<center><font size=6>Law-Chat Bot</center>""")
        gr.Markdown(
            """\
<center><font size=3>\
(本系统仅供参考，最终的判决应由法院根据具体情况综合考虑。)</center>""")
        

        chatbot = gr.Chatbot(label='Law-Chat', elem_classes="control-height",)
        query = gr.Textbox(lines=2, label='Input')
        task_history = gr.State([])

        with gr.Row():
            empty_btn = gr.Button("🧹 Clear History (清除历史)")
            submit_btn = gr.Button("🚀 Submit (发送)")
            regen_btn = gr.Button("🤔️ Regenerate (重试)")

        submit_btn.click(predict, [query, chatbot, task_history], [chatbot], show_progress=True)
        submit_btn.click(reset_user_input, [], [query])
        empty_btn.click(reset_state, [chatbot, task_history], outputs=[chatbot], show_progress=True)
        regen_btn.click(regenerate, [chatbot, task_history], [chatbot], show_progress=True)
       
        
        

        gr.Markdown("""\
<br><center><font size=4>
国家法律法规数据库 <a href="https://flk.npc.gov.cn/">👩🏻‍⚖️</a> | 
北大法宝<a href="https://www.pkulaw.com/law?isFromV5=1">⚖️</a>｜ 
中国法律服务网 <a href="https://www.12348.gov.cn/#/homepage">🕵</a> | 
律之星<a href="https://www.law-star.com/">👮🏻‍♂️</a> ｜ 
律法案例速查 <a href="https://www.sousoufa.cn/">👮🏻‍♀️</a> | 
中国裁判文书网<a href="https://wenshu.court.gov.cn/">👨‍⚖️</a>｜
</center></br>""")
        gr.Markdown("""\
<center><font size=2>Note: We strongly advise users not to knowingly generate or allow others to knowingly generate harmful content, \
including hate speech, violence, pornography, deception, etc. </center>\
<br><center><font size=2>(注：我们强烈建议，用户不应传播及不应允许他人传播以下内容，\
包括但不限于仇恨言论、暴力、色情、欺诈相关的有害信息。)</center></br>""")
        
    demo.queue().launch(
        share=args.share,
        #share=True,
        inbrowser=args.inbrowser,
        server_port=args.server_port,
        server_name=args.server_name,
        allowed_paths=["./", ".", "logo.png","background.png"]
    )


def main():
    args = _get_args()

    model, tokenizer, config = _load_model_tokenizer(args)

    _launch_demo(args, model, tokenizer, config)


if __name__ == '__main__':
    main()
