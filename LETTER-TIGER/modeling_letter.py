from transformers.models.t5.configuration_t5 import T5Config
from transformers.models.t5.modeling_t5 import (
    T5Stack, T5Block, T5LayerNorm, T5LayerSelfAttention, T5LayerFF, T5LayerCrossAttention,
    T5PreTrainedModel, T5ForConditionalGeneration
)
import torch
from torch import nn
import copy
import torch
import torch.nn as nn
import json
import torch.nn.functional as F
import numpy as np
from torch.nn import CrossEntropyLoss

from transformers.modeling_outputs import ModelOutput, BaseModelOutput, BaseModelOutputWithPast, BaseModelOutputWithPastAndCrossAttentions, Seq2SeqLMOutput, Seq2SeqModelOutput
from transformers.modeling_utils import PreTrainedModel, find_pruneable_heads_and_indices, prune_linear_layer
from transformers.utils import logging
from transformers import BeamScorer, BeamSearchScorer
def sigmoid(x):
    return 1 / (1 + torch.exp(-x))


class LETTER(T5ForConditionalGeneration):

    def __init__(self, config: T5Config):

        super().__init__(config)

        # You can add parameters out here.
        self.temperature = 1.0

    def set_hyper(self,temperature):
        self.temperature = temperature


    def ranking_loss(self, lm_logits, labels):
        if labels is not None:
            t_logits = lm_logits/self.temperature
            loss_fct = CrossEntropyLoss(ignore_index=-100)
            # move labels to correct device to enable PP
            labels = labels.to(lm_logits.device)
            loss = loss_fct(t_logits.view(-1, t_logits.size(-1)), labels.view(-1))
        return loss


    def total_loss(self, lm_logits, labels, decoder_input_ids):
        loss = self.ranking_loss(lm_logits, labels)             
        return loss

    def forward(
        self,
        input_ids=None,
        whole_word_ids=None,
        attention_mask=None,
        encoder_outputs=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        cross_attn_head_mask = None,
        past_key_values=None,
        use_cache=None,
        labels=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        head_mask=None,
        decoder_head_mask = None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        reduce_loss=False,

        return_hidden_state=False,

        **kwargs,
    ):
        r"""

        """
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if head_mask is not None and decoder_head_mask is None:
            if self.config.num_layers == self.config.num_decoder_layers:
                decoder_head_mask = head_mask

        # Encode if needed (training, first prediction pass)
        if encoder_outputs is None:
            # Convert encoder inputs in embeddings if needed
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        elif return_dict and not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
            )

        hidden_states = encoder_outputs[0]

        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)

        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            # get decoder inputs from shifting lm labels to the right
            decoder_input_ids = self._shift_right(labels)

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)
            hidden_states = hidden_states.to(self.decoder.first_device)
            if decoder_input_ids is not None:
                decoder_input_ids = decoder_input_ids.to(self.decoder.first_device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.decoder.first_device)
            if decoder_attention_mask is not None:
                decoder_attention_mask = decoder_attention_mask.to(self.decoder.first_device)

        # Decode
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            inputs_embeds=decoder_inputs_embeds,
            past_key_values=past_key_values,

            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = decoder_outputs[0]

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.encoder.first_device)
            self.lm_head = self.lm_head.to(self.encoder.first_device)
            sequence_output = sequence_output.to(self.lm_head.weight.device)

        if self.config.tie_word_embeddings:
            # Rescale output before projecting on vocab
            # See https://github.com/tensorflow/mesh/blob/fa19d69eafc9a482aff0b59ddd96b025c0cb207d/mesh_tensorflow/transformer/transformer.py#L586
            sequence_output = sequence_output * (self.model_dim**-0.5)

        lm_logits = self.lm_head(sequence_output)
        
        # ------------------------------------------
        # Loss Computing!
        loss = None
        loss = self.total_loss(lm_logits, labels, decoder_input_ids)

        # ------------------------------------------

        if not return_dict:
            output = (lm_logits,) + decoder_outputs[1:] + encoder_outputs
            return ((loss,) + output) if loss is not None else output

        return Seq2SeqLMOutput(
            loss=loss,
            logits=lm_logits,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )


class TIGER(T5ForConditionalGeneration):

    def __init__(self, config: T5Config):

        super().__init__(config)

        # You can add parameters out here.
        self.temperature = 1.0

    def set_hyper(self,temperature):
        self.temperature = temperature

    
    def gen_loss(self, lm_logits, labels):
        if labels is not None:
            t_logits = lm_logits
            loss_fct = CrossEntropyLoss(ignore_index=-100)
            # move labels to correct device to enable PP
            labels = labels.to(lm_logits.device)
            loss = loss_fct(t_logits.view(-1, t_logits.size(-1)), labels.view(-1))
        return loss


    def total_loss(self, lm_logits, labels, decoder_input_ids):        
        loss = self.gen_loss(lm_logits, labels)             
        return loss

    def forward(
        self,
        input_ids=None,
        whole_word_ids=None,
        attention_mask=None,
        encoder_outputs=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        cross_attn_head_mask = None,
        past_key_values=None,
        use_cache=None,
        labels=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        head_mask=None,
        decoder_head_mask = None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        reduce_loss=False,

        return_hidden_state=False,

        **kwargs,
    ):
        r"""

        """
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if head_mask is not None and decoder_head_mask is None:
            if self.config.num_layers == self.config.num_decoder_layers:
                decoder_head_mask = head_mask

        # Encode if needed (training, first prediction pass)
        if encoder_outputs is None:
            # Convert encoder inputs in embeddings if needed
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        elif return_dict and not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
            )

        hidden_states = encoder_outputs[0]

        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)

        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            # get decoder inputs from shifting lm labels to the right
            decoder_input_ids = self._shift_right(labels)

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)
            hidden_states = hidden_states.to(self.decoder.first_device)
            if decoder_input_ids is not None:
                decoder_input_ids = decoder_input_ids.to(self.decoder.first_device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.decoder.first_device)
            if decoder_attention_mask is not None:
                decoder_attention_mask = decoder_attention_mask.to(self.decoder.first_device)

        # Decode
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            inputs_embeds=decoder_inputs_embeds,
            past_key_values=past_key_values,

            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = decoder_outputs[0]

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.encoder.first_device)
            self.lm_head = self.lm_head.to(self.encoder.first_device)
            sequence_output = sequence_output.to(self.lm_head.weight.device)

        if self.config.tie_word_embeddings:
            # Rescale output before projecting on vocab
            # See https://github.com/tensorflow/mesh/blob/fa19d69eafc9a482aff0b59ddd96b025c0cb207d/mesh_tensorflow/transformer/transformer.py#L586
            sequence_output = sequence_output * (self.model_dim**-0.5)

        lm_logits = self.lm_head(sequence_output)
        
        # ------------------------------------------
        # Loss Computing!
        loss = None
        loss = self.total_loss(lm_logits, labels, decoder_input_ids)

        # ------------------------------------------

        if not return_dict:
            output = (lm_logits,) + decoder_outputs[1:] + encoder_outputs
            return ((loss,) + output) if loss is not None else output

        return Seq2SeqLMOutput(
            loss=loss,
            logits=lm_logits,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )


class TIGER_continue(T5ForConditionalGeneration):

    def __init__(self, config: T5Config):

        super().__init__(config)

        # You can add parameters out here.
        self.temperature = 1.0

    def set_hyper(self,temperature):
        self.temperature = temperature

    
    def gen_loss(self, lm_logits, labels):
        if labels is not None:
            t_logits = lm_logits
            loss_fct = CrossEntropyLoss(ignore_index=-100)
            # move labels to correct device to enable PP
            labels = labels.to(lm_logits.device)
            loss = loss_fct(t_logits.view(-1, t_logits.size(-1)), labels.view(-1))
        return loss


    def total_loss(self, lm_logits, labels, decoder_input_ids):        
        loss = self.gen_loss(lm_logits, labels)             
        return loss

    def forward(
        self,
        input_ids=None,
        whole_word_ids=None,
        attention_mask=None,
        encoder_outputs=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        cross_attn_head_mask = None,
        past_key_values=None,
        use_cache=None,
        labels=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        head_mask=None,
        decoder_head_mask = None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        reduce_loss=False,

        return_hidden_state=False,

        **kwargs,
    ):
        r"""

        """
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if head_mask is not None and decoder_head_mask is None:
            if self.config.num_layers == self.config.num_decoder_layers:
                decoder_head_mask = head_mask

        # Encode if needed (training, first prediction pass)
        if encoder_outputs is None:
            # Convert encoder inputs in embeddings if needed
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        elif return_dict and not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
            )

        hidden_states = encoder_outputs[0]

        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)

        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            # get decoder inputs from shifting lm labels to the right
            decoder_input_ids = self._shift_right(labels)

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)
            hidden_states = hidden_states.to(self.decoder.first_device)
            if decoder_input_ids is not None:
                decoder_input_ids = decoder_input_ids.to(self.decoder.first_device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.decoder.first_device)
            if decoder_attention_mask is not None:
                decoder_attention_mask = decoder_attention_mask.to(self.decoder.first_device)

        # Decode
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            inputs_embeds=decoder_inputs_embeds,
            past_key_values=past_key_values,

            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = decoder_outputs[0]

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.encoder.first_device)
            self.lm_head = self.lm_head.to(self.encoder.first_device)
            sequence_output = sequence_output.to(self.lm_head.weight.device)

        if self.config.tie_word_embeddings:
            # Rescale output before projecting on vocab
            # See https://github.com/tensorflow/mesh/blob/fa19d69eafc9a482aff0b59ddd96b025c0cb207d/mesh_tensorflow/transformer/transformer.py#L586
            sequence_output = sequence_output * (self.model_dim**-0.5)

        lm_logits = self.lm_head(sequence_output)
        
        # ------------------------------------------
        # Loss Computing!
        loss = None
        loss = self.total_loss(lm_logits, labels, decoder_input_ids)

        # ------------------------------------------

        if not return_dict:
            output = (lm_logits,) + decoder_outputs[1:] + encoder_outputs
            return ((loss,) + output) if loss is not None else output

        return Seq2SeqLMOutput(
            loss=loss,
            logits=lm_logits,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )



class TIGER_continue_embd(T5ForConditionalGeneration):

    def __init__(self, config: T5Config):

        super().__init__(config)

        # You can add parameters out here.
        self.temperature = 1.0

    def set_hyper(self,temperature):
        self.temperature = temperature

    
    def gen_loss(self, lm_logits, labels):
        if labels is not None:
            t_logits = lm_logits
            loss_fct = CrossEntropyLoss(ignore_index=-100)
            # move labels to correct device to enable PP
            labels = labels.to(lm_logits.device)
            loss = loss_fct(t_logits.view(-1, t_logits.size(-1)), labels.view(-1))
        return loss


    def total_loss(self, lm_logits, labels, decoder_input_ids):        
        loss = self.gen_loss(lm_logits, labels)             
        return loss

    def apply_alpha_mix(self, input_ids: torch.Tensor, alpha: float=0.1) -> torch.Tensor:
        """
        对 encoder 输入做 alpha-mix:
        假设 input_ids 的前 N 个位置是若干组 (item3, review3)，
        每 6 个 token 为一组：
            [t0, t1, t2] -> item 的 3 个 token
            [t3, t4, t5] -> review 的 3 个 token

        我这里的策略是：只替换 review 的三位：
            emb_review_mix = (1-alpha) * emb_item + alpha * emb_review
            然后把 emb_review_mix 写回 t3,t4,t5 对应的位置。

        如果你想 item 也替换，可以在下面改逻辑。
        """
        # 原始 embedding: [B, L, D]
        inputs_embeds = self.shared(input_ids)
        bsz, seqlen, hid = inputs_embeds.size()

        # 只对完整的 6 的倍数长度部分做 alpha-mix，多余尾巴不动
        num_full_groups = seqlen // 6
        if num_full_groups == 0:
            # 没有成组的 token，直接返回
            return inputs_embeds

        prefix_len = num_full_groups * 6  # 要处理的前缀长度
        prefix_embeds = inputs_embeds[:, :prefix_len, :]  # [B, 6G, D]

        # reshape 成 [B, G, 6, D]
        prefix_embeds = prefix_embeds.view(bsz, num_full_groups, 6, hid)

        # [B, G, 3, D]
        item_embeds = prefix_embeds[:, :, 0:3, :]
        review_embeds = prefix_embeds[:, :, 3:6, :]

        # alpha-mix（这里只生成“新的 review”）
        mixed_review = (1.0 - alpha) * item_embeds + alpha * review_embeds  # [B, G, 3, D]

        # 把混合后的向量写回 review 的三个位置
        prefix_embeds[:, :, 3:6, :] = mixed_review

        # reshape 回 [B, 6G, D]
        prefix_embeds = prefix_embeds.view(bsz, prefix_len, hid)

        # 把前缀替换回去，后面的 token（比如别的信息或 padding）保持不变
        inputs_embeds = inputs_embeds.clone()
        inputs_embeds[:, :prefix_len, :] = prefix_embeds

        return inputs_embeds
    
    def forward(
        self,
        input_ids=None,
        whole_word_ids=None,
        attention_mask=None,
        encoder_outputs=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        cross_attn_head_mask = None,
        past_key_values=None,
        use_cache=None,
        labels=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        head_mask=None,
        decoder_head_mask = None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        reduce_loss=False,

        return_hidden_state=False,
        alpha_mix=0.1,

        **kwargs,
    ):
        r"""

        """
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if head_mask is not None and decoder_head_mask is None:
            if self.config.num_layers == self.config.num_decoder_layers:
                decoder_head_mask = head_mask
        # print(alpha_mix,input_ids,inputs_embeds)
        # Encode if needed (training, first prediction pass)
        if encoder_outputs is None:
            # 如果传入了 alpha_mix，就自己先算 inputs_embeds
            if alpha_mix is not None and input_ids is not None and inputs_embeds is None:
                inputs_embeds = self.apply_alpha_mix(input_ids)
                input_ids = None  # 用 inputs_embeds 走 encoder
                # print("\alpha = ", alpha_mix)

                # print("\alpha = ", alpha_mix)

            # Convert encoder inputs in embeddings if needed
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        # # Encode if needed (training, first prediction pass)
        # if encoder_outputs is None:
        #     # Convert encoder inputs in embeddings if needed
        #     encoder_outputs = self.encoder(
        #         input_ids=input_ids,
        #         attention_mask=attention_mask,
        #         inputs_embeds=inputs_embeds,
        #         head_mask=head_mask,
        #         output_attentions=output_attentions,
        #         output_hidden_states=output_hidden_states,
        #         return_dict=return_dict,
        #     )
        elif return_dict and not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
            )

        hidden_states = encoder_outputs[0]

        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)

        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            # get decoder inputs from shifting lm labels to the right
            decoder_input_ids = self._shift_right(labels)

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)
            hidden_states = hidden_states.to(self.decoder.first_device)
            if decoder_input_ids is not None:
                decoder_input_ids = decoder_input_ids.to(self.decoder.first_device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.decoder.first_device)
            if decoder_attention_mask is not None:
                decoder_attention_mask = decoder_attention_mask.to(self.decoder.first_device)

        # Decode
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            inputs_embeds=decoder_inputs_embeds,
            past_key_values=past_key_values,

            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = decoder_outputs[0]

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.encoder.first_device)
            self.lm_head = self.lm_head.to(self.encoder.first_device)
            sequence_output = sequence_output.to(self.lm_head.weight.device)

        if self.config.tie_word_embeddings:
            # Rescale output before projecting on vocab
            # See https://github.com/tensorflow/mesh/blob/fa19d69eafc9a482aff0b59ddd96b025c0cb207d/mesh_tensorflow/transformer/transformer.py#L586
            sequence_output = sequence_output * (self.model_dim**-0.5)

        lm_logits = self.lm_head(sequence_output)
        
        # ------------------------------------------
        # Loss Computing!
        loss = None
        if labels is not None:
            loss = self.total_loss(lm_logits, labels, decoder_input_ids)

        # ------------------------------------------

        if not return_dict:
            output = (lm_logits,) + decoder_outputs[1:] + encoder_outputs
            return ((loss,) + output) if loss is not None else output

        return Seq2SeqLMOutput(
            loss=loss,
            logits=lm_logits,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )




class TIGER_continue_embd_compress(T5ForConditionalGeneration):

    def __init__(self, config: T5Config):

        super().__init__(config)

        # You can add parameters out here.
        self.temperature = 1.0
        # 新增：一个简单的可学习 gate，把 sim 映射到 alpha
        
        hidden_dim = config.d_model   # 比如 768 或 1024
        gate_in = hidden_dim * 2

        # 一个简单的 2-layer MLP 做 gate
        self.alpha_gate = nn.Sequential(
            nn.Linear(gate_in, 16),
            # nn.ReLU(),
            nn.Linear(16, 1),   # 输出一个标量 logits
        )
        # nn.init.zeros_(self.alpha_gate[-1].weight)
        # nn.init.constant_(self.alpha_gate[-1].bias, -4.0)

    def set_hyper(self,temperature):
        self.temperature = temperature

    
    def gen_loss(self, lm_logits, labels):
        if labels is not None:
            t_logits = lm_logits
            loss_fct = CrossEntropyLoss(ignore_index=-100)
            # move labels to correct device to enable PP
            labels = labels.to(lm_logits.device)
            loss = loss_fct(t_logits.view(-1, t_logits.size(-1)), labels.view(-1))
        return loss


    def total_loss(self, lm_logits, labels, decoder_input_ids):        
        loss = self.gen_loss(lm_logits, labels)             
        return loss
        
    def apply_alpha_mix_and_compress(
        self,
        input_ids: torch.Tensor,        # [B, L]
        attention_mask: torch.Tensor,   # [B, L]
        alpha: float=0.3,
        gate_thresh: float=0.7,
        alpha_cap: float=0.1,
        sid_num: int=4,
    ):
        """
        每 2*sid_num 个 token 视为一组: [0,1,2]=item, [3,4,5]=review
        先做 alpha-mix, 得到 sid_num 个 mixed token，
        然后只保留这 sid_num 个，逻辑上“删掉” review 2*sid_num个 token。

        返回:
            mixed_embeds: [B, G*sid_num + tail, D]
            new_mask    : [B, G*sid_num + tail]
        """

        # 原始 embedding
        inputs_embeds = self.shared(input_ids)  # [B, L, D]
        bsz, seqlen, hid = inputs_embeds.size()

        num_full_groups = seqlen // (2*sid_num)
        if num_full_groups == 0:
            # 没有完整的 2*sid_num-token 组，直接返回原始
            return inputs_embeds, attention_mask

        prefix_len = num_full_groups * (2*sid_num)       # 要处理的前缀长度
        tail_len = seqlen - prefix_len         # 可能存在的尾巴 token 数

        # 处理前缀 [B, 2*sid_num*G, D]
        prefix_embeds = inputs_embeds[:, :prefix_len, :]          # [B, 6G, D]
        prefix_mask   = attention_mask[:, :prefix_len]            # [B, 6G]

        # reshape 为 [B, G, 2*sid_num, D] / [B, G, 2*sid_num]
        prefix_embeds = prefix_embeds.view(bsz, num_full_groups, (2*sid_num), hid)
        prefix_mask   = prefix_mask.view(bsz, num_full_groups, (2*sid_num))

        # [B, G, sid_num, D]
        item_embeds   = prefix_embeds[:, :, 0:sid_num, :]
        review_embeds = prefix_embeds[:, :, sid_num:2*sid_num, :]

        # alpha-mix, 得到 sid_num 个 mixed token
        item_mean   = item_embeds.mean(dim=2)
        review_mean = review_embeds.mean(dim=2)

        # 归一化后算余弦相似度
        

        # # ======== 逐 token 计算相似度 + gate + 融合 ========
        # item_embeds, review_embeds: [B, G, 3, D]
        # 我们对最后一维做 normalize，然后逐位置点乘
        # item_norm   = F.normalize(item_embeds, dim=-1)    # [B, G, 3, D]
        # review_norm = F.normalize(review_embeds, dim=-1)  # [B, G, 3, D]

        # # 逐 token 余弦相似度：sum over D
        # sim_tokens = (item_norm * review_norm).sum(dim=-1, keepdim=True)  # [B, G, 3, 1], ∈[-1,1]
        # sim_low  = 0.1     # 低于这个，直接 alpQha=0
        # sim_high = 0.9     # 高于这个，认为跟 item 太像，视为 sim_high
        # alpha_min = 0.0
        # alpha_max = 0.5

        # # 1) 先把 sim 截断到 [sim_low, sim_high]
        # # sim_tokens: [B, G, 3, 1]
        # sim_clipped = sim_tokens.clamp(sim_low, sim_high)              # [B, G, 3, 1]

        # # 2) 线性归一化到 [0,1]
        # t = (sim_clipped - sim_low) / (sim_high - sim_low)             # [B, G, 3, 1], ∈[0,1]

        # # 3) 映射到 [alpha_min, alpha_max]
        # alpha_tokens = alpha_min + t * (alpha_max - alpha_min)         # [B, G, 3, 1]

        # # 4) 对 sim < sim_low 的位置，强制 alpha=0（真正“筛掉”）
        # alpha_tokens = torch.where(
        #     sim_tokens >= sim_low,
        #     alpha_tokens,
        #     torch.zeros_like(alpha_tokens),
        # )                                                              # [B, G, 3, 1]

        # # alpha_tokens 就是逐 token 真正要用的 alpha（gated + band-pass）
        # gated_alpha = alpha_tokens                                     # [B, G, 3, 1]

        # # ======== 3个token做整体 算计算相似度 + gate + 融合 ======== recall 10和20有提升
        # item_norm   = F.normalize(item_mean, dim=-1)
        # review_norm = F.normalize(review_mean, dim=-1)
        # sim = (item_norm * review_norm).sum(dim=-1, keepdim=True)  # [B, G, 1], ∈[-1,1]
        # # 阈值版本
        # sim_low  = 0.6     # 低于这个，直接 alpha=0
        # sim_high = 0.9     # 高于这个，认为跟 item 太像，视为 sim_high
        # alpha_min = 0.1
        # alpha_max = 0.4

        # # 先把 sim 截断到 [sim_low, sim_high]
        # sim_clipped = sim.clamp(sim_low, sim_high)              # [B,G,1]

        # # 线性归一化到 [0,1]
        # t = (sim_clipped - sim_low) / (sim_high - sim_low)      # ∈[0,1]

        # # 映射到 [alpha_min, alpha_max]
        # alpha_tensor = alpha_min + t * (alpha_max - alpha_min)  # [B,G,1]

        # # 3) 对 sim<sim_low 的，强制 alpha=0（真正“筛掉”）
        # alpha_tensor = torch.where(
        #     sim >= sim_low,
        #     alpha_tensor,
        #     torch.zeros_like(alpha_tensor),
        # )

        # gated_alpha = alpha_tensor.unsqueeze(2)              # [B,G,1,1]

        # # ======== 3个token做整体 算计算相似度 + 大融合 ========
        # # 映射到 [0,1] 当 alpha，并 clamp 一下保证数值安全
        # alpha_tensor = 0.5 * (sim + 1.0)           # [B, G, 1]
        # alpha_tensor = alpha_tensor.clamp(0.0, 1.0)

        # # 扩展成 [B, G, 1, 1] 方便广播到 3 个 token
        # # alpha_expanded = alpha_tensor.unsqueeze(2) # [B, G, 1, 1]
        # gated_alpha = torch.where(
        #     alpha_tensor >= gate_thresh,
        #     alpha,
        #     torch.zeros_like(alpha_tensor),
        # )                                                           # [B, G, 1]
        # gated_alpha = torch.clamp(gated_alpha, max=alpha_cap)       # [B, G, 1]
        # gated_alpha = gated_alpha.unsqueeze(2) 

        # ======== 3个token做整体 算计算相似度+ training + gate + 融合 ========
        # item_norm   = F.normalize(item_mean, dim=-1)
        # review_norm = F.normalize(review_mean, dim=-1)
        # sim = (item_norm * review_norm).sum(dim=-1, keepdim=True)  # [B, G, 1], ∈[-1,1]
        gate_input = torch.cat([item_mean, review_mean], dim=-1)  
        B, G, _ = gate_input.shape
        gate_input_flat = gate_input.view(B * G, -1)    # [B*G, 2D]
        alpha_logits = self.alpha_gate(gate_input_flat)  # [B*G, 1]
        alpha_logits = alpha_logits.view(B, G, 1)        # [B, G, 1]
        # 映射到 [alpha_min, alpha_max]
        # alpha_tensor = sim * alpha_logits
        alpha_unit = alpha_logits        # [B,G,1]
        alpha_unit = torch.sigmoid(alpha_logits)         # [B,G,1]

        # alpha_unit = torch.where(
        #     alpha_unit >= 0.5,
        #     alpha_unit,
        #     torch.zeros_like(alpha_unit),
        # )   
        
        alpha_tensor = alpha * alpha_unit   
        gated_alpha = alpha_tensor.unsqueeze(2)              # [B,G,1,1]

        # alpha-mix, 得到 3 个 mixed token
        mixed = (1.0 - gated_alpha) * item_embeds + gated_alpha * review_embeds  # [B, G, 3, D]

        # mask 只保留前 3 个位置的 mask（一般 item/review mask 都是 1，这里选 item 的就行）
        mixed_mask = prefix_mask[:, :, 0:sid_num]                           # [B, G, 3]

        # reshape 回 [B, G*3, D] / [B, G*3]
        # mixed = mixed.view(bsz, num_full_groups * 3, hid)
        # mixed_mask = mixed_mask.view(bsz, num_full_groups * 3)
        mixed = mixed.contiguous().view(bsz, num_full_groups * sid_num, hid)
        mixed_mask = mixed_mask.contiguous().view(bsz, num_full_groups * sid_num)

        # 如果后面还有尾巴 token（比如别的信息），原样拼回去
        if tail_len > 0:
            tail_embeds = inputs_embeds[:, prefix_len:, :]          # [B, tail, D]
            tail_mask   = attention_mask[:, prefix_len:]            # [B, tail]

            mixed = torch.cat([mixed, tail_embeds], dim=1)          # [B, G*3 + tail, D]
            mixed_mask = torch.cat([mixed_mask, tail_mask], dim=1)  # [B, G*3 + tail]

        return mixed, mixed_mask

    def forward(
        self,
        input_ids=None,
        whole_word_ids=None,
        attention_mask=None,
        encoder_outputs=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        cross_attn_head_mask = None,
        past_key_values=None,
        use_cache=None,
        labels=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        head_mask=None,
        decoder_head_mask = None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        reduce_loss=False,

        return_hidden_state=False,
        alpha_mix=0.1,

        **kwargs,
    ):
        r"""

        """
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if head_mask is not None and decoder_head_mask is None:
            if self.config.num_layers == self.config.num_decoder_layers:
                decoder_head_mask = head_mask
        # print(alpha_mix,input_ids,inputs_embeds)
        # Encode if needed (training, first prediction pass)
        if encoder_outputs is None:
            # 如果传入了 alpha_mix，就自己先算 inputs_embeds
            if alpha_mix is not None and input_ids is not None and inputs_embeds is None:
                inputs_embeds, attention_mask = self.apply_alpha_mix_and_compress(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                input_ids = None  # 后面 encoder 只用 embeds
                # print("\alpha = ", alpha_mix)

            # Convert encoder inputs in embeddings if needed
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        # # Encode if needed (training, first prediction pass)
        # if encoder_outputs is None:
        #     # Convert encoder inputs in embeddings if needed
        #     encoder_outputs = self.encoder(
        #         input_ids=input_ids,
        #         attention_mask=attention_mask,
        #         inputs_embeds=inputs_embeds,
        #         head_mask=head_mask,
        #         output_attentions=output_attentions,
        #         output_hidden_states=output_hidden_states,
        #         return_dict=return_dict,
        #     )
        elif return_dict and not isinstance(encoder_outputs, BaseModelOutput):
            encoder_outputs = BaseModelOutput(
                last_hidden_state=encoder_outputs[0],
                hidden_states=encoder_outputs[1] if len(encoder_outputs) > 1 else None,
                attentions=encoder_outputs[2] if len(encoder_outputs) > 2 else None,
            )

        hidden_states = encoder_outputs[0]

        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)

        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            # get decoder inputs from shifting lm labels to the right
            decoder_input_ids = self._shift_right(labels)

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.decoder.first_device)
            hidden_states = hidden_states.to(self.decoder.first_device)
            if decoder_input_ids is not None:
                decoder_input_ids = decoder_input_ids.to(self.decoder.first_device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.decoder.first_device)
            if decoder_attention_mask is not None:
                decoder_attention_mask = decoder_attention_mask.to(self.decoder.first_device)

        # Decode
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            inputs_embeds=decoder_inputs_embeds,
            past_key_values=past_key_values,

            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = decoder_outputs[0]

        # Set device for model parallelism
        if self.model_parallel:
            torch.cuda.set_device(self.encoder.first_device)
            self.lm_head = self.lm_head.to(self.encoder.first_device)
            sequence_output = sequence_output.to(self.lm_head.weight.device)

        if self.config.tie_word_embeddings:
            # Rescale output before projecting on vocab
            # See https://github.com/tensorflow/mesh/blob/fa19d69eafc9a482aff0b59ddd96b025c0cb207d/mesh_tensorflow/transformer/transformer.py#L586
            sequence_output = sequence_output * (self.model_dim**-0.5)

        lm_logits = self.lm_head(sequence_output)
        
        # ------------------------------------------
        # Loss Computing!
        loss = None
        if labels is not None:
            loss = self.total_loss(lm_logits, labels, decoder_input_ids)

        # ------------------------------------------

        if not return_dict:
            output = (lm_logits,) + decoder_outputs[1:] + encoder_outputs
            return ((loss,) + output) if loss is not None else output

        return Seq2SeqLMOutput(
            loss=loss,
            logits=lm_logits,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )
