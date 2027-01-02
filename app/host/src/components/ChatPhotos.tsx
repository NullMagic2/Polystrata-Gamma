import { tr } from '../lib/i18n';
import { useEffect, useState } from 'react';
import { photoData, type ChatPhoto } from '../lib/chat-photos';
import { Dialog, IconBtn } from './ui';
export function ChatPhotos({ photos, onRemove }: {
    photos: ChatPhoto[];
    onRemove?: (id: string) => void;
}) {
    const [images, setImages] = useState<{
        id: string;
        name: string;
        url: string | null;
    }[]>([]);
    const [preview, setPreview] = useState<{
        id: string;
        name: string;
        url: string;
    } | null>(null);
    useEffect(() => {
        let current = true;
        void Promise.allSettled(photos.map(async (photo) => ({ ...await photoData(photo), id: photo.id }))).then(results => {
            if (!current) return;
            setImages(results.map((r, idx) => r.status === 'fulfilled'
                ? r.value
                : { id: photos[idx].id, name: photos[idx].name, url: null }));
        });
        return () => { current = false; };
    }, [photos]);
    return (<>
      <div className="chat-photos">{tr(images.map(i => <div key={i.id}>{i.url ? <button type="button" className="chat-photo__btn" aria-label={tr("Preview {0}", [i.name])} onClick={() => setPreview({ id: i.id, name: i.name, url: i.url! })}><img src={i.url} alt={i.name}/><span>{i.name}</span></button> : <span className="chat-photo__btn"><span>{i.name}</span></span>}{tr(onRemove ? <IconBtn name="x" title={tr("Remove {0}", [i.name])} onClick={() => onRemove(i.id)}/> : null)}</div>))}</div>
      <Dialog open={!!preview} wide title={preview?.name ?? ''} onClose={() => setPreview(null)} className="photo-lightbox">
        {preview ? <div className="photo-lightbox__frame"><img src={preview.url} alt={preview.name}/></div> : null}
      </Dialog>
    </>);
}
