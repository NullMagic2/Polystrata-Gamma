import { LANGUAGES, tr } from '../lib/i18n';
import { setLanguage, useStore } from '../lib/store';
import { Select } from './ui';

// Local 4:3 artwork from flag-icons 7.3.2 (MIT, public/flags/LICENSE).
const choices = LANGUAGES.map(({ value, label, flag }) => ({
    value, label,
    leading: <img className="language-flag" src={`/flags/${flag}.svg`} width={24} height={18} alt=""/>,
}));

export function LanguagePicker() {
    const language = useStore(s => s.language);
    return <div className="language-field">
        <Select translateLabels={false} ariaLabel={tr('Language')} value={language}
            options={choices} menuMinWidth={264} menuMaxHeight={510} onChange={setLanguage}/>
    </div>;
}
