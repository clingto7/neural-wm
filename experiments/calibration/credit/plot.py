"""6E diagnostics. Plot only frozen test results."""
from pathlib import Path
import json
import sys
from PIL import Image,ImageDraw,ImageFont

out = Path(sys.argv[1])
real = json.loads((out/'held.json').read_text())
synth = json.loads((out/'synthetic.json').read_text())['summary']
scale = 2
page = Image.new('RGB',(1400*scale,835*scale),'#f5f7fa')
draw = ImageDraw.Draw(page)
ink,gray,green,blue,orange = '#122e45','#485e72','#00776c','#2652b5','#b84920'
fonts = {n:ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n*scale)
         for n in (17,19,21,24,32)}


def label(x,y,text,n=19,color=ink,anchor='lt'):
    draw.text((scale*x,scale*y),text,font=fonts[n],fill=color,anchor=anchor)


def rect(x,y,w,h,fill):
    draw.rectangle((scale*x,scale*y,scale*(x+w),scale*(y+h)),fill=fill)


label(46,34,'继续优化同一段视频，哪次参数更新让轨迹变差了？',32)
label(46,90,'5D 客厅    联合 46 步与 92 步之间的物理参数变化    ·    40 个新动作    ·    31 帧球心 RMSE',21,gray)
rect(44,144,643,365,'white')
rect(710,144,646,365,'white')
label(68,169,'每次只切换一个参数，平均误差变化',24)
label(68,215,'每行比较 8 对组合，正值表示轨迹变差，单位 cm',17,gray)
for i,(k,name) in enumerate(zip(real['effects'],['阻尼','摩擦','重力','刚度'])):
    y = 273+i*59
    x = 278
    val = real['effects'][k]['mean_cm']
    label(72,y,name,21,anchor='lm')
    rect(190,y-1,358,2,'#e1e8ef')
    rect(x-1,y-20,2,40,'#8ea1ac')
    color = orange if val>0 else green
    rect(x+min(0,val)*355,y-9,abs(val)*355,18,color)
    label(662,y,f'{val:+.3f}',21,color,'rm')
label(734,169,'不同释放高度下的平均轨迹误差',24)
label(735,214,'每组 5 个初速度，单位 cm',17,gray)
for x,k,c in [(1025,'46 步',blue),(1160,'92 步',orange)]:
    rect(x,220,22,4,c)
    label(x+30,212,k,17,c)
for v in (0,3,6,9,12):
    y = 450-v*16
    rect(785,y,513,1,'#d7e1eb')
    label(773,y,str(v),17,gray,'rm')
for i,gap in enumerate((4,12,16,21,29,33,40,49)):
    x = 818+i*64
    label(x,465,str(gap),17,gray,'mt')
    for offset,tag,color in [(-19,'J',blue),(2,'K',orange)]:
        h = real['summary'][tag]['by_gap'][i]*16
        rect(x+offset,450-h,17,h,color)
label(1310,465,'cm',17,gray)
label(46,550,'独立合成对照    从 12 种更新中选择，能否改善新动作预测？',24)
label(46,593,'M6 简化高斯    ·    96 个世界，各 8 种扰动    ·    选择均使用 31 帧    ·    3 个留出动作平均球心 RMSE',19,gray)
for i,(k,title) in enumerate([('P1V1','固定联合更新'),('A_full','原视频选择'),('B','另一次冲量选择'),('B_turn','另一次冲量并换机位'),('B_reset','另一次冲量并校准相机')]):
    x = 44+i*265
    rect(x,642,251,109,'white')
    label(x+14,657,title,19,gray)
    label(x+14,696,f"{synth[k]['cm']:.3f} cm",24,ink)
label(46,782,'上图只归因于本次具体更新。下方使用解析高斯与 MJX，校准相机指在同机位将水平偏移和曝光误差设为零。',17,gray)
page.resize((1400,835),Image.Resampling.LANCZOS).save(out/'credit.png')
