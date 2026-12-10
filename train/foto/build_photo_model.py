import pandas as pd, numpy as np, json, sys
R='/tmp/th/Thesis_2_Multimodal_Hotel-main/'
a=pd.read_csv(R+'theme_outputs/merged/photo_theme_assignments.csv')
h=pd.read_csv(R+'clean_dataset/hotels.csv')[['place_id','hotel_stars','fold']]
a=a.merge(h,on='place_id',how='inner')
tt=pd.read_csv(R+'theme_outputs/merged/theme_table.csv')
NAMES={'Pools':'Kolam renang','Bathroom':'Kamar mandi','Beach':'Pantai','Selfie':'Swafoto','Entrance':'Pintu masuk',
 'Bedroom':'Kamar tidur','Landscape View':'Pemandangan terbuka','Food and Beverages':'Makanan dan minuman',
 'Damaged/Unclean Facility':'Fasilitas rusak atau kotor','Hotel Lobby':'Lobi hotel','TV':'TV','Hallway':'Lorong',
 'City View':'Pemandangan kota','Nature':'Taman dan alam','Parking / Front View':'Parkir dan tampak depan',
 'Balcony':'Balkon','Drinks and Beverage Facility':'Fasilitas minuman'}
TOPIC={'Pools':'Kolam dan fasilitas luar','Bathroom':'Kamar mandi dan air','Beach':'Pemandangan dan suasana',
 'Entrance':'Lokasi dan akses','Bedroom':'Kamar dan tempat tidur','Landscape View':'Pemandangan dan suasana',
 'Food and Beverages':'Sarapan dan makanan','Damaged/Unclean Facility':'Keluhan kebersihan','TV':'Kamar dan tempat tidur',
 'City View':'Pemandangan dan suasana','Nature':'Pemandangan dan suasana','Parking / Front View':'Lokasi dan akses',
 'Balcony':'Pemandangan dan suasana','Drinks and Beverage Facility':'Sarapan dan makanan'}
def rates(df):
    # rata-rata per hotel (hotel-balanced) bagian foto tiap tema, per kelas bintang, dengan smoothing
    s=pd.crosstab(df.place_id,df.merged_theme_id,normalize='index')
    s=s.reindex(columns=tt.merged_theme_id,fill_value=0)
    st=df.groupby('place_id').hotel_stars.first()
    m=s.groupby(st).mean()
    m=(m+0.002); m=m.div(m.sum(axis=1),axis=0)
    return {int(t):[round(float(x),5) for x in m.loc[t]] for t in m.index}, df.groupby('hotel_stars').place_id.nunique().to_dict()
which=sys.argv[1] if len(sys.argv)>1 else 'all'
df=a if which=='all' else a[a.fold!=0]
r,nh=rates(df)
out={'source':'Thesis_2_Multimodal_Hotel: theme_outputs/merged (K=20 -> 17 tema), foto ulasan Google Maps',
 'n_photos':int(len(df)),'hotels_per_tier':{int(k):int(v) for k,v in nh.items()},
 'themes':[{'id':int(r_.merged_theme_id),'en':r_.merged_theme,'name':NAMES[r_.merged_theme],'misc':bool(r_.is_misc),
            'topic':TOPIC.get(r_.merged_theme)} for r_ in tt.itertuples()],
 'rate':r}
json.dump(out,open(sys.argv[2],'w'),ensure_ascii=False)
print(which,len(df))
