const path=require('path');
const sharp=require(process.env.JHM_SHARP || 'sharp');
const input=process.argv[2],target=process.argv[3];
(async()=>{ await sharp(input,{density:192}).flatten({background:'#fff'}).withMetadata({density:300}).png().toFile(path.join(target,'Graphical_Abstract.png'));
await sharp(path.join(target,'Graphical_Abstract.png')).withMetadata({density:300}).tiff({compression:'lzw'}).toFile(path.join(target,'Graphical_Abstract.tif'));
})();
