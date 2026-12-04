import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import torch.optim as optim

class PatchEmbedding(nn.Module):
    def __init__(self,image_size,patch_size,in_channels,embed_dim):
        super().__init__()
        self.patch_embed=nn.Conv2d(in_channels=in_channels,out_channels=embed_dim,
                                   kernel_size=patch_size,stride=patch_size)
        self.class_embedding=nn.Parameter(torch.randn(1,1,embed_dim))

        self.positional_embedding=nn.Parameter(
            torch.randn(1,(image_size // patch_size)**2+1,embed_dim))

        self.transformer=nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=12,
                dim_feedforward=embed_dim*4,
                batch_first=True),
            
            num_layers=12
        )
        self.ln_post=nn.LayerNorm(embed_dim)
        self.projection=nn.Parameter(torch.randn(embed_dim,256))
        
    def forward(self,x):
        x=self.patch_embed(x)
        x=x.flatten(2)
        x=x.transpose(1,2)
        class_token=self.class_embedding.expand(x.shape[0],-1,-1)
        x=torch.cat([class_token,x],dim=1)

        x+=self.positional_embedding
        x=self.transformer(x)

        x=x[:,0,:]
        x=self.ln_post(x)
        x=x@self.projection
        return x
    
class TokenEmbedding(nn.Module):
    def __init__(self,vocab_size,embed_dim,context_length):
        super().__init__()
        self.embedding=nn.Embedding(num_embeddings=vocab_size,
                                    embedding_dim=embed_dim)
        self.positional_embedding=nn.Parameter(
            torch.randn(1,context_length,embed_dim) )

        self.transformer=nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=8,
                dim_feedforward=embed_dim*4,
                batch_first=True),
            num_layers=12)
        self.ln_final=nn.LayerNorm(embed_dim)
        self.text_projection=nn.Parameter(torch.randn(embed_dim,256))
        
    def forward(self,x):
        token_ids=x
        x=self.embedding(x)
        x=x+self.positional_embedding[:,:x.shape[1],:]
        mask=build_causal_mask(x.shape[1]).to(x.device)
        x=self.transformer(x,mask=mask)

        eot_positions=(token_ids==99).int().argmax(dim=1)
        x=x[torch.arange(x.shape[0]),eot_positions]

        x=self.ln_final(x)
        x=x@self.text_projection
        return x

def build_causal_mask(context_length):
    mask=torch.triu(
        torch.ones(context_length,context_length),
        diagonal=1)

    mask=mask.masked_fill(mask==1,float("-inf"))
    return mask


class CLIP(nn.Module):
    def __init__(self):
        super().__init__()

        self.image_encoder = PatchEmbedding(
            image_size=224,
            patch_size=16,
            in_channels=3,
            embed_dim=768
        )

        self.text_encoder = TokenEmbedding(
            vocab_size=10000,
            embed_dim=512,
            context_length=77
        )

        self.logit_scale = nn.Parameter(
            torch.tensor(1 / 0.07).log()
        )

    def forward(self, images, token_ids):
        image_features = self.image_encoder(images)
        text_features = self.text_encoder(token_ids)

        image_features = image_features / image_features.norm(
            dim=-1, keepdim=True
        )
        text_features = text_features / text_features.norm(
            dim=-1, keepdim=True
        )

        logits_per_image = (
            self.logit_scale.exp()
            * image_features @ text_features.T
        )

        logits_per_text = logits_per_image.T

        return logits_per_image, logits_per_text


def contrastive_loss(logits_per_image, logits_per_text):
    batch_size = logits_per_image.shape[0]

    labels = torch.arange(
        batch_size,
        device=logits_per_image.device
    )

    loss_i = nn.CrossEntropyLoss()(
        logits_per_image, labels
    )

    loss_t = nn.CrossEntropyLoss()(
        logits_per_text, labels
    )

    return (loss_i + loss_t) / 2


// 新增加一个分词器tokenizer
class SimpleTokenizer:
    def __init__(self,context_length=77):
        self.context_length=context_length
        self.vocab={
                "<PAD>":0,
                "<UNK>":1,
                "<EOT>":99,
        }

    def encode(self,text):
        words=text.lower().split()

        token_ids=[]
        for word in words:
            if word not in self.vocab:
                self.vocab[word]=len(self.vocab)+1
            token_ids.append(self.vocab[word])

        token_ids.append(99)
        token_ids=token_ids[:self.context_length]
        token_ids[-1]=99
        
        token_ids+=[0]*(self.context_length-len(token_ids))

        return torch.tensor(token_ids,dtype=torch.long)
                

tokenizer = SimpleTokenizer()

text = "A photo of a cat"
token_ids = tokenizer.encode(text)

print(tokenizer.vocab)
print(token_ids)
print(token_ids.shape)


tokenizer = SimpleTokenizer()

captions = [
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a car"
]

for caption in captions:
    print(caption)
    print(tokenizer.encode(caption)[:10])


from torch.utils.data import Dataset, DataLoader
import torch

images = torch.randn(3, 3, 224, 224)

captions = [
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a car"
]


class CLIPDataset(Dataset):
    def __init__(self, images, captions, tokenizer):
        self.images = images
        self.captions = captions
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        caption = self.captions[idx]

        token_ids = self.tokenizer.encode(caption)

        return image, token_ids

tokenizer = SimpleTokenizer()

dataset = CLIPDataset(images, captions, tokenizer)

dataloader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

for image_batch, text_batch in dataloader:
    print(image_batch.shape)
    print(text_batch.shape)
    break

device = torch.device("cpu")

print("当前运行设备：", device)

model = CLIP().to(device)
optimizer=optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.01)


num_epochs=5
for epoch in range(num_epochs):
    model.train()
    total_loss=0
    for image_batch,text_batch in dataloader:
        image_batch=image_batch.to(device)
        text_batch=text_batch.to(device)

        logits_per_image,logits_per_text=model(
                    image_batch,text_batch)
        loss=contrastive_loss(logits_per_image,logits_per_text)
        optimizer.zero_grad()
        loss.backward()

        optimizer.step()
        total_loss+=loss.item()

    avg_loss=total_loss/len(dataloader)

    print(f"Epoch {epoch+1},Loss:{avg_loss:.4f}")


torch.save(model.state_dict(),"clip_model.pth")
print("模型保存成功")

loaded_model=CLIP().to(device)
loaded_model.load_state_dict(
    torch.load("clip_model.pth",map_location=device))

loaded_model.eval()
print("模型加载成功")

image_batch,text_batch=next(iter(dataloader))
with torch.no_grad():
    logits_per_image,logits_per_text=loaded_model(
        image_batch.to(device),
        text_batch.to(device)
    )

image_to_text=logits_per_image.argmax(dim=1)
text_to_image=logits_per_text.argmax(dim=1)

texts=["a photo of a cat","a photo of a dog","a photo of a car"]
for i ,text_idx in enumerate(image_to_text):
    print(f"图像{i} 最匹配的文本：{texts[text_idx.item()]}")


from pathlib import Path
import pandas as pd

data_root=Path(r"D:\AI_Projects\CLIP\data\Flickr8k")
caption_file=list(data_root.rglob("*.token.txt"))[0]
data=[]
with open(caption_file,"r",encoding="utf-8") as f:
    for line in f:
        filename,caption=line.strip().split("\t")
        image_name=filename.split("#")[0]

        data.append({
            "image":image_name,
            "caption":caption
        })

df=pd.DataFrame(data)
print("描述总数：",len(df))
print("图片数量:",df["image"].nunique())
df.head()

from PIL import Image
from IPython.display import display

image_root = list(data_root.rglob("*.jpg"))[0].parent

# 获取第一张图片的文件名
image_name = df.iloc[0]["image"]

# 读取图片
image = Image.open(image_root / image_name).convert("RGB")

print("图片名称：", image_name)
print("图片尺寸：", image.size)
print("对应描述：", df[df["image"] == image_name]["caption"].tolist())

display(image)

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import torch

# 图片预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# 图文数据集
class FlickrDataset(Dataset):
    def __init__(self, dataframe, image_root, tokenizer, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_root = image_root
        self.tokenizer = tokenizer
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = self.image_root / row["image"]
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        caption = row["caption"]
        text = self.tokenizer.encode(caption)

        return image, text

small_df = df.head(100)

dataset = FlickrDataset(
    dataframe=small_df,
    image_root=image_root,
    tokenizer=tokenizer,
    transform=transform
)

dataloader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0
)

print("数据集大小：", len(dataset))

image_batch, text_batch = next(iter(dataloader))

print("图片 Batch 形状：", image_batch.shape)
print("文本 Batch 形状：", text_batch.shape)
print("文本 Token 最大值：", text_batch.max().item())

print("文本编码结果：")
print(text_batch)

for name,layer in model.named_modules():
    if isinstance(layer,torch.nn.Embedding):
        print(name,"词表大小:",layer.num_embeddings)
print("当前token最大值： ",text_batch.max().item())


num_epochs=2
for epoch in range(num_epochs):
    model.train()
    total_loss=0

    for image_batch,text_batch in dataloader:
        image_batch=image_batch.to(device)
        text_batch=text_batch.to(device)

        logits_per_image,logits_per_text=model(image_batch,text_batch)

        loss=contrastive_loss(logits_per_image,logits_per_text)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()

    avg_loss=total_loss/len(dataloader)
    print(f"Epoch {epoch+1}, Loss:{avg_loss:.4f}")


torch.save(model.state_dict(),"flickr8k_clip.pth")
model.eval()

image_batch, text_batch = next(iter(dataloader))

with torch.no_grad():
    logits_per_image, logits_per_text = model(
        image_batch.to(device),
        text_batch.to(device)
    )

print("图像到文本相似度：")
print(logits_per_image)

print("文本到图像相似度：")
print(logits_per_text)

print("图像最匹配的文本索引：")
print(logits_per_image.argmax(dim=1))












